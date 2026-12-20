"""Supervisor 串行 Agent 循环、降级与结果构造（Mixin）。"""

from __future__ import annotations

from typing import Any

from app.agents.supervisor.budget import (
    BudgetTermination,
    BudgetTracker,
    TerminationReason,
)
from app.agents.supervisor.compact import _counts_from_dict
from app.agents.supervisor.converters import elapsed_ms, merge_cases, merge_chunks, merge_images
from app.agents.supervisor.dispatch import dispatch_milvus, dispatch_object, dispatch_pg
from app.agents.supervisor.events import _emit_llm_event
from app.agents.supervisor.evidence import judge_evidence_sufficient
from app.agents.supervisor.state import AgentState
from app.core.langfuse import child_trace_scope, current_request_id, update_observation
from app.observability.metrics import record_budget_termination, record_fallback
from app.services.query.models import RetrievalResult


class AgentLoopMixin:
    """无 Deep Agent 或降级时的串行编排路径。"""

    def _run_agent_loop(
        self,
        question: str,
        filters: Any | None,
        top_k: int,
        slots: dict[str, Any],
        fast: RetrievalResult | None,
        tracker: BudgetTracker,
        extra_warning: str = "",
        on_event: Any | None = None,
        on_delta: Any | None = None,
    ) -> dict[str, Any]:
        """执行受预算约束的 ReAct 循环并合成回答。

        参数说明：
            on_delta: 可选回答增量回调；提供时合成阶段走 synthesize_stream
                      边生成边回调，否则保持全量 synthesize。
        """
        warnings = list(fast.warnings) if fast else []
        if extra_warning:
            warnings.append(extra_warning)
        state = AgentState(
            request_id=current_request_id(),
            question=question,
            filters=filters,
            top_k=top_k,
            slots=slots,
            warnings=warnings,
        )
        if fast:
            state.cases = list(fast.cases)
            state.chunks = list(fast.chunks)
            state.images = list(fast.images)
        runs: list[dict[str, Any]] = []
        try:
            # Step 1：PG 子 Agent 反思重写（内部最多两轮检索）。
            tracker.check()
            tracker.steps += 1
            with child_trace_scope(
                name=f"pg_agent.step_{tracker.steps}", as_type="agent",
                input={"question": question, "slots": slots},
            ) as span:
                pg_result = dispatch_pg(question, slots, fast, tracker, self.pg_agent)
                update_observation(span, output={
                    "status": pg_result.status.value,
                    "cases": len(pg_result.evidence.get("cases") or []),
                    "reflection": pg_result.reflection,
                })
            runs.append(pg_result.record_run(f"step{tracker.steps}", elapsed_ms(pg_result)))
            if on_event is not None:
                on_event({
                    "event_id": f"loop-pg-{tracker.steps}",
                    "type": "tool",
                    "tool": "pg_count_cases" if slots.get("count_question") else "pg_find_cases",
                    "agent": "pg_agent",
                    "status": "completed",
                })
            state.cases = merge_cases(state.cases, pg_result.evidence.get("cases"))
            state.warnings.extend(pg_result.warnings)
            if slots.get("count_question") and pg_result.evidence.get("counts"):
                # 计数模式：把确定性计数写入共享状态。
                # total>0 时仍需 Milvus 拿原文详情（两阶段），因此不早停；
                # total=0 时无个例可查，直接结束。
                state.counts = _counts_from_dict(pg_result.evidence.get("counts"))
                sufficient = state.counts.total <= 0
            else:
                sufficient, _reason = judge_evidence_sufficient(
                    slots, state.cases, state.chunks
                )
            if not sufficient:
                # Step 2：Milvus 子 Agent（带 PG case_ids 白名单）。
                tracker.check()
                tracker.steps += 1
                case_ids = [case.case_id for case in state.cases] or None
                if state.counts and state.counts.case_ids:
                    case_ids = state.counts.case_ids
                with child_trace_scope(
                    name=f"milvus_agent.step_{tracker.steps}", as_type="agent",
                    input={"question": question, "case_ids": case_ids},
                ) as span:
                    milvus_result = dispatch_milvus(
                        question, slots, case_ids, top_k, tracker, self.milvus_agent
                    )
                    update_observation(span, output={
                        "status": milvus_result.status.value,
                        "chunks": len(milvus_result.evidence.get("chunks") or []),
                        "reflection": milvus_result.reflection,
                    })
                runs.append(milvus_result.record_run(
                    f"step{tracker.steps}", elapsed_ms(milvus_result)
                ))
                if on_event is not None:
                    on_event({
                        "event_id": f"loop-milvus-{tracker.steps}",
                        "type": "tool",
                        "tool": "milvus_search_chunks",
                        "agent": "milvus_agent",
                        "status": "completed",
                    })
                state.chunks = merge_chunks(
                    state.chunks, milvus_result.evidence.get("chunks")
                )
                state.warnings.extend(milvus_result.warnings)
                sufficient, _reason = judge_evidence_sufficient(
                    slots, state.cases, state.chunks
                )
            if state.has_evidence():
                # Step 3：Object 子 Agent 装配图件（失败不阻断回答）。
                try:
                    tracker.check()
                    tracker.steps += 1
                    with child_trace_scope(
                        name=f"object_agent.step_{tracker.steps}", as_type="agent",
                        input={"case_ids": [c.case_id for c in state.cases]},
                    ) as span:
                        obj_result = dispatch_object(state, tracker, self.object_agent)
                        update_observation(span, output={
                            "status": obj_result.status.value,
                            "images": len(obj_result.evidence.get("images") or []),
                            "reflection": obj_result.reflection,
                        })
                    runs.append(obj_result.record_run(
                        f"step{tracker.steps}", elapsed_ms(obj_result)
                    ))
                    if on_event is not None:
                        on_event({
                            "event_id": f"loop-object-{tracker.steps}",
                            "type": "tool",
                            "tool": "object_lookup_images",
                            "agent": "object_agent",
                            "status": "completed",
                        })
                    state.images = merge_images(
                        state.images, obj_result.evidence.get("images")
                    )
                    state.warnings.extend(obj_result.warnings)
                except BudgetTermination:
                    raise
                except Exception as exc:
                    state.warnings.append(f"图件装配降级：{type(exc).__name__}")
            result = self._build_result(state)
            with child_trace_scope(
                name="synthesize", as_type="chain",
                input={"route": result.route},
            ) as span:
                if on_delta is not None and hasattr(self.qa, "synthesize_stream"):
                    _emit_llm_event(on_event, "loop-llm-synthesize", status="running")
                    response = self._synthesize_streaming(result, on_delta)
                    _emit_llm_event(on_event, "loop-llm-synthesize", status="completed")
                else:
                    _emit_llm_event(on_event, "loop-llm-synthesize", status="running")
                    response = self.qa.synthesize(result)
                    _emit_llm_event(on_event, "loop-llm-synthesize", status="completed")
                update_observation(span, output={
                    "llm_used": response.get("llm_used"),
                })
            return self._finalize(
                response, slots, tracker, runs,
                "completed" if state.has_evidence() else "no_evidence",
            )
        except BudgetTermination as exc:
            return self._degrade(question, filters, top_k, slots, tracker, runs,
                                 exc.termination_reason)
        except Exception as exc:
            return self._degrade(question, filters, top_k, slots, tracker, runs,
                                 "internal_error", extra_warning=str(exc))

    def _build_result(self, state: AgentState) -> RetrievalResult:
        """把证据包组装为可合成的检索结果。"""
        filters = state.filters.to_dict() if state.filters else {}
        if not filters and state.slots:
            filters = {
                "disasters": state.slots.get("disasters") or [],
                "regions": state.slots.get("regions") or [],
                "metrics": [
                    {"code": code}
                    for code in (state.slots.get("metric_codes") or [])
                ],
                "location_question": bool(state.slots.get("location_question")),
            }
        return RetrievalResult(
            question=state.question,
            route="agent_loop",
            filters=filters,
            cases=state.cases,
            chunks=state.chunks,
            images=state.images,
            warnings=state.warnings,
            counts=state.counts,
            delegation_replies=state.delegation_replies,
            matched_cases=list(state.matched_cases),
            forecast_summary=dict(state.forecast_summary),
            forecast_tips=list(state.forecast_tips),
        )

    def _degrade(
        self,
        question: str,
        filters: Any | None,
        top_k: int,
        slots: dict[str, Any],
        tracker: BudgetTracker,
        runs: list[dict[str, Any]],
        reason: str,
        extra_warning: str = "",
    ) -> dict[str, Any]:
        """预算超限或异常时降级回确定性单轮管线。"""
        warnings = [f"Agent 循环终止：{reason}"]
        record_budget_termination(reason)
        record_fallback("agent_runtime", reason)
        if extra_warning:
            warnings.append(extra_warning)
        if reason == TerminationReason.CANCELLED_BY_CLIENT.value:
            response = {
                "question": question,
                "answer": "",
                "route": "cancelled",
                "llm_used": False,
                "llm_status": "cancelled_by_client",
                "filters": {},
                "reference_cases": [],
                "cases": [],
                "chunks": [],
                "images": [],
                "citations": [],
                "warnings": warnings,
                "counts": None,
                "delegation_replies": [],
                "matched_cases": [],
                "forecast_summary": {},
                "forecast_tips": [],
            }
            return self._finalize(
                response,
                slots,
                tracker,
                runs,
                TerminationReason.CANCELLED_BY_CLIENT.value,
            )
        try:
            with child_trace_scope(
                name="degraded", as_type="chain", input={"reason": reason},
            ) as span:
                response = self.qa.answer(question, filters=filters, top_k=top_k)
                update_observation(span, output={
                    "llm_used": response.get("llm_used"),
                })
        except Exception as exc:
            response = {
                "question": question,
                "answer": "检索与回答服务暂时不可用。",
                "route": "degraded",
                "llm_used": False,
                "llm_status": f"error:{type(exc).__name__}",
                "filters": {},
                "reference_cases": [],
                "cases": [],
                "chunks": [],
                "images": [],
                "citations": [],
                "warnings": warnings + [str(exc)],
            }
        response.setdefault("warnings", []).extend(warnings)
        return self._finalize(response, slots, tracker, runs, reason)
