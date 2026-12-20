"""Supervisor Deep Agents 深度调度、相似意图分类与流式合成（Mixin）。"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage

from app.agents.harness.cancellation import cancellation_scope
from app.agents.harness.progress_bridge import reset_progress_sink, set_progress_sink
from app.agents.harness.stream_model_middleware import stream_emit
from app.agents.supervisor.budget import BudgetTermination, BudgetTracker
from app.agents.supervisor.compact import _counts_from_dict
from app.agents.supervisor.converters import elapsed_ms, merge_cases, merge_chunks, merge_images
from app.agents.supervisor.dispatch import dispatch_pg
from app.agents.supervisor.events import AgentEventCallbackHandler, _emit_llm_event
from app.agents.supervisor.evidence import judge_evidence_sufficient
from app.agents.supervisor.extraction import (
    _extract_deep_evidence,
    _extract_final_answer,
    _final_answer_is_unfinished,
    _final_answer_too_weak,
)
from app.agents.supervisor.prompts import _compose_deep_task, _needs_deep_agent
from app.agents.supervisor.state import AgentState
from app.core.langfuse import (
    a_route_scope,
    build_langchain_callback,
    child_trace_scope,
    current_request_id,
    flush_langfuse,
    update_observation,
)
from app.observability.metrics import record_route
from app.services.query.models import RetrievalResult
from app.services.query.answer_verifier import verify_answer_against_evidence


class DeepPathMixin:
    """Deep Agent 调度、图调用、流式合成与相似意图分类。"""

    def _chat_available(self) -> bool:
        """安全判断聊天客户端是否可用（联网搜索依赖）。"""
        try:
            return bool(self.chat and self.chat.is_available())
        except Exception:
            return False

    def _synthesize_streaming(
        self,
        result: RetrievalResult,
        on_delta: Any,
    ) -> dict[str, Any]:
        """流式合成：把 qa.synthesize_stream 的增量逐段交给 on_delta。

        参数说明：
            result: 已装配证据的检索结果。
            on_delta: 回答增量回调（收到一段文本即推送 SSE）。
        返回：
            与 synthesize 兼容的完整响应字典（synthesize_stream 最后一条）。
        """
        response: dict[str, Any] | None = None
        for item in self.qa.synthesize_stream(result):
            if "delta" in item:
                on_delta(str(item["delta"]))
            else:
                response = item["response"]
        return response or self.qa.synthesize(result)

    def _run_deep_agent(
        self,
        question: str,
        filters: Any | None,
        top_k: int,
        slots: dict[str, Any],
        fast: RetrievalResult | None,
        tracker: BudgetTracker,
        on_event: Any | None = None,
        on_delta: Any | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """Deep Agents 生产路径：确定性预检 → 图委派（plan + 子 Agent）→ 证据合并 → 合成。

        参数说明：
            on_delta: 可选回答增量回调；deep 预检短路/回退合成阶段走
                      synthesize_stream 边生成边回调，图内最终回答保持原逻辑。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters，显式覆盖文本推断。
            top_k: 检索候选数。
            slots: 意图槽位。
            fast: 快速路径检索结果。
            tracker: 预算计数器。
        返回：
            与 _answer_impl 一致的标准响应；预算超限或异常时降级回确定性单轮管线。
        """
        state = AgentState(
            request_id=current_request_id(),
            question=question,
            filters=filters,
            top_k=top_k,
            slots=slots,
            warnings=list(fast.warnings) if fast else [],
        )
        if fast:
            state.cases = list(fast.cases)
            state.chunks = list(fast.chunks)
            state.images = list(fast.images)
        runs: list[dict[str, Any]] = []
        try:
            # 1) 确定性预检：PG 计数/检索，保证 counts 与 case_ids 白名单准确。
            tracker.check()
            tracker.steps += 1
            with child_trace_scope(
                name=f"deep_prepass.step_{tracker.steps}", as_type="agent",
                input={"question": question, "slots": slots},
            ) as span:
                pg_result = dispatch_pg(question, slots, fast, tracker, self.pg_agent)
                update_observation(span, output={
                    "status": pg_result.status.value,
                    "cases": len(pg_result.evidence.get("cases") or []),
                    "counts": bool(pg_result.evidence.get("counts")),
                })
            runs.append(pg_result.record_run(
                f"step{tracker.steps}", elapsed_ms(pg_result)
            ))
            state.cases = merge_cases(state.cases, pg_result.evidence.get("cases"))
            if pg_result.evidence.get("counts"):
                state.counts = _counts_from_dict(pg_result.evidence["counts"])
            # 跨轮指代：证据包收窄到记忆白名单内个例，避免 fast/prepass
            # 把白名单外个例（如 2.19）的 chunks 带入合成与校验。
            if slots.get("cross_turn_ref") and slots.get("memory_case_refs"):
                whitelist_ids = {
                    str(ref.get("case_id") or "")
                    for ref in slots["memory_case_refs"]
                }
                state.cases = [
                    case for case in state.cases if case.case_id in whitelist_ids
                ]
                state.chunks = [
                    chunk for chunk in state.chunks
                    if chunk.case_id in whitelist_ids
                ]
                state.images = [
                    image for image in state.images
                    if image.case_id in whitelist_ids
                ]

            # 1.5) 确定性短路：纯结构化/计数问题（证据已覆盖且不含深度编排信号）
            #      直接合成，避免无谓的 LLM plan 与委派开销。
            sufficient, _reason = judge_evidence_sufficient(
                slots, state.cases, state.chunks
            )
            if sufficient and not _needs_deep_agent(slots, question):
                result = self._build_result(state)
                with child_trace_scope(
                    name="deep_prepass_synthesize", as_type="chain",
                    input={"route": result.route, "deterministic": True},
                ) as span:
                    if on_delta is not None and hasattr(self.qa, "synthesize_stream"):
                        _emit_llm_event(on_event, "deep-prepass-llm", status="running")
                        response = self._synthesize_streaming(result, on_delta)
                        _emit_llm_event(on_event, "deep-prepass-llm", status="completed")
                    else:
                        _emit_llm_event(on_event, "deep-prepass-llm", status="running")
                        response = self.qa.synthesize(result)
                        _emit_llm_event(on_event, "deep-prepass-llm", status="completed")
                    update_observation(span, output={
                        "llm_used": response.get("llm_used"),
                    })
                return self._finalize(response, slots, tracker, runs, "completed")

            # 2) 组装委派任务并调用 Deep Agents 图（plan + 子 Agent 委派）。
            task_text = _compose_deep_task(question, state)
            graph_result = self._invoke_deep_graph(
                task_text,
                on_event=on_event,
                on_delta=on_delta,
                cancel_event=cancel_event,
            )
            # 3) 从图输出消息提取计划步骤、委派记录与结构化证据。
            plan_steps, delegation_runs, evidence = _extract_deep_evidence(graph_result)
            # 流式场景：以实时回调收集的事件作为权威 runs（含子 Agent 内部工具调用），
            # 保证前端 retrieval 合并后与实时展示一致；非流式保持原提取逻辑。
            live_events = graph_result.get("agent_events")
            if live_events:
                runs.extend(live_events)
            else:
                runs.extend(plan_steps)
                runs.extend(delegation_runs)
            state.delegation_replies = list(evidence.get("delegation_replies") or [])
            state.cases = merge_cases(state.cases, evidence.get("cases"))
            state.chunks = merge_chunks(state.chunks, evidence.get("chunks"))
            state.images = merge_images(state.images, evidence.get("images"))
            state.matched_cases = list(evidence.get("matched_cases") or [])
            state.forecast_summary = dict(evidence.get("forecast_summary") or {})
            state.forecast_tips = list(evidence.get("forecast_tips") or [])
            if evidence.get("counts"):
                state.counts = _counts_from_dict(evidence["counts"])

            if not state.has_evidence():
                return self._degrade(
                    question, filters, top_k, slots, tracker, runs,
                    "deep_agent_no_evidence",
                    extra_warning="Deep Agent 未产出可用的结构化证据。",
                )
            # 4) 合成：优先采用 Deep Agent 最终回答（需通过证据一致性校验），
            #    校验失败时回退 qa.synthesize（证据约束重写，不产生材料外事实）。
            result = self._build_result(state)
            final_answer = _extract_final_answer(
                graph_result.get("messages") or []
            )
            # 防模型“回声”任务文本：把委派任务原样返回视为未回答，
            # 走证据约束合成，避免任务文本被当作最终答案。
            if final_answer and final_answer.strip() == task_text.strip():
                final_answer = ""
            # 方案 B：图内零执行检测——deep agent 没有产生任何计划/委派/
            # 工具调用产出时，其"最终回答"只是模型的一次裸文本输出
            # （常为思考/计划，如"我需要：…"），不可信，强制清空走证据
            # 约束合成，避免未完成文本透传页面。prepass 的 state.cases
            # （含 warnings）仍作为合成素材，保证回答真实有据。
            if (
                not plan_steps
                and not delegation_runs
                and not evidence.get("cases")
                and not evidence.get("chunks")
                and not evidence.get("images")
                and not evidence.get("counts")
            ):
                result.warnings.append(
                    "Deep Agent 图内未执行任何工具/委派，已改用证据约束合成回答。"
                )
                final_answer = ""
            # 方案 D：未完成语态拦截——即使图内有执行，最终回答若以
            # "我需要/首先/接下来"等计划措辞开头，仍视为未有效回答，
            # 改走证据约束合成（与方案 B 双保险）。
            if final_answer and _final_answer_is_unfinished(final_answer):
                result.warnings.append(
                    "Deep Agent 回答为未完成语态，已改用证据约束合成。"
                )
                final_answer = ""
            with child_trace_scope(
                name="deep_synthesize", as_type="chain",
                input={"route": result.route, "answer_length": len(final_answer)},
            ) as span:
                # B-1：相似个例路由为参考分析型回答（含匹配分数/相似度百分比），
                # 跳过带单位数值断言，避免“相似度 85%”被当作证据数值误杀；
                # 普通路由保持严格校验。
                check_numbers = slots.get("route") != "similar_cases"
                # P1-2：主 Agent 最后一条回答"过弱"（很短且无任何证据引用/数值）时
                # 视为未有效回答，改走证据约束合成，避免敷衍/编造内容直接透传；
                # 相似个例路由保持 B-1 语义，跳过该兜底。
                if (
                    check_numbers
                    and final_answer
                    and _final_answer_too_weak(final_answer, result)
                ):
                    result.warnings.append(
                        "Deep Agent 最终回答过短且未引用证据，已改用证据约束合成。"
                    )
                    final_answer = ""
                if final_answer:
                    verified = verify_answer_against_evidence(
                        final_answer, result, check_numbers=check_numbers,
                    )
                    if verified:
                        response = self.qa.synthesize_with_answer(result, final_answer)
                        update_observation(span, output={
                            "llm_used": True, "verified": True,
                            "delegation_replies": result.delegation_replies,
                        })
                    else:
                        # M4/B-2：不丢弃 Deep 图已生成好的 final_answer。
                        # 校验只作提示：保留原文并追加 warning，避免页面退化 fallback。
                        result.warnings.append(
                            "Deep Agent 回答未通过证据数值校验，已保留其原文；引用数据请以证据为准。"
                        )
                        response = self.qa.synthesize_with_answer(result, final_answer)
                        update_observation(span, output={
                            "llm_used": True, "verified": False, "kept_final_answer": True,
                            "delegation_replies": result.delegation_replies,
                        })
                else:
                    if on_delta is not None and hasattr(self.qa, "synthesize_stream"):
                        response = self._synthesize_streaming(result, on_delta)
                    else:
                        response = self.qa.synthesize(result)
                    update_observation(span, output={
                        "llm_used": response.get("llm_used"),
                        "verified": False,
                        "delegation_replies": result.delegation_replies,
                    })
            return self._finalize(response, slots, tracker, runs, "completed")
        except BudgetTermination as exc:
            return self._degrade(question, filters, top_k, slots, tracker, runs,
                                 exc.termination_reason)
        except Exception as exc:
            # Deep Agent 调用异常（如网络不可用）：回退确定性 Agent 循环，
            # 保留 PG→Milvus→Object 的离线升级行为，服务不挂；
            # 同时把预检/图调用失败原因透传为 warning，避免用户只见 internal_error。
            return self._run_agent_loop(
                question, filters, top_k, slots, fast, tracker,
                extra_warning=f"Deep 预检/图调用异常：{type(exc).__name__}: {exc}",
                on_event=on_event,
                on_delta=on_delta,
            )

    def _invoke_deep_graph(
        self,
        task_text: str,
        on_event: Any | None = None,
        on_delta: Any | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """调用 Deep Agents 图；A 路线开启时挂 Langfuse callback 展开图内 span。

        参数说明：
            task_text: 委派任务全文（_compose_deep_task 生成）。
            on_event: 可选实时事件回调；提供时额外挂 AgentEventCallbackHandler，
                      并把收集到的执行事件以 "agent_events" 键随结果返回。
            on_delta: 可选回答增量回调；Deep 主 Agent 图内模型执行时逐块转发。
        返回：
            graph.invoke() 的 {"messages": [...]}；提供 on_event 时额外含 agent_events。
        """
        callbacks: list[Any] = []
        handler = build_langchain_callback(self.settings)
        if handler is not None:
            callbacks.append(handler)
        event_handler: AgentEventCallbackHandler | None = None
        if on_event is not None:
            event_handler = AgentEventCallbackHandler(on_event)
            callbacks.append(event_handler)
        # 进度桥接：把节点级进度快照翻译成 progress 事件实时推 SSE。
        # smart_case_match_search 工具在同一线程读取该回调并透传，让前端
        # 能看到"正在提炼第 2/3 个相似个例"等细粒度阶段；非流式时静默。
        def progress_emit(snapshot: dict[str, Any]) -> None:
            if on_event is None:
                return
            on_event({
                "type": "progress",
                "status": "running",
                "agent": "smart_case_match_agent",
                "node": str(snapshot.get("node") or ""),
                "message": str(snapshot.get("message") or ""),
                "percentage": int(snapshot.get("percentage") or 0),
            })

        sink_token = set_progress_sink(progress_emit if on_event is not None else None)
        # 阶段7 A/B：按 request_id 分桶路由 A/B 版 Deep Agent（未启用 A/B 时恒为 A）。
        # 分桶结果写入 app_agent_routes_total{route="ab_A"/"ab_B"} 供 Grafana 观察分流。
        agent = self.deep_agent
        ab_bucket = "A"
        if self.ab_router is not None and self.deep_agent is not None:
            ab_bucket, agent = self.ab_router.get_agent(current_request_id())
        record_route(f"ab_{ab_bucket}")
        try:
            if not callbacks:
                # 未启用 A 路线且非流式：保持原有调用方式（LangGraph 自动生成 callback）。
                with stream_emit(on_delta):
                    with cancellation_scope(cancel_event):
                        result = agent.invoke(
                            {"messages": [HumanMessage(content=task_text)]}
                        )
            else:
                with a_route_scope():
                    with stream_emit(on_delta):
                        with cancellation_scope(cancel_event):
                            result = agent.invoke(
                                {"messages": [HumanMessage(content=task_text)]},
                                config={"callbacks": callbacks},
                            )
                # 主动冲刷，让 deep 图内的 span 尽快导出可见。
                flush_langfuse()
        finally:
            reset_progress_sink(sink_token)
        if event_handler is not None:
            return {**result, "agent_events": event_handler.events}
        return result

    def _classify_similar_intent(self, question: str) -> bool:
        """用 LLM 判断问题是否需要相似个例匹配（规则层未命中时的语义兜底）。

        参数说明：
            question: 用户原始问题。
        返回：
            需要相似个例匹配返回 True；模型不可用/解析失败返回 False（回退规则结果）。
        """
        chat = self.chat or getattr(self.qa, "chat", None)
        if chat is None:
            return False
        try:
            available = chat.is_available()
        except Exception:
            available = False
        if not available:
            return False
        system_prompt = (
            "你是气象灾害问答系统的意图分类器。判断用户问题是否需要"
            "“从历史个例库匹配相似个例做参考研判/预警”。\n"
            "判定为需要(true)的场景：\n"
            "- 用户描述了一个当前/新发生的灾害过程（实况、降水量、站点等），"
            "并要求分析/预警/预报/预判/参考；\n"
            "- 用户问“像历史上的哪次/有没有类似过程/相似个例参考/怎么做预报”。\n"
            "判定为不需要(false)的场景：\n"
            "- 只问历史统计/计数（几次、多少）；\n"
            "- 用户询问/分析的是知识库中已有的具体个例（问题含具体历史日期、"
            "库内过程名称，或指代上一轮已定位的个例）→ 返回 false；\n"
            "- 用户只要求分析某次已知历史过程（如“分析一下7月28日强对流天气过程”），"
            "没有给出当前灾害实况描述 → 返回 false；\n"
            "- 只问某个历史时段/个例的实况细节；\n"
            "- 普通知识问答。\n"
            "只输出 JSON，不要输出其他内容："
            "{\"need_similar_case\": true或false, \"reason\": \"一句话\"}"
        )
        try:
            with child_trace_scope(
                name="intent_classifier", as_type="chain",
                input={"question": question},
            ) as span:
                result = chat.chat(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                    temperature=0.0,
                    model=getattr(self.settings, "dashscope_supervisor_model", None),
                )
                text = str(result.get("content") or "").strip()
                payload = json.loads(text)
                need = bool(payload.get("need_similar_case"))
                update_observation(span, output={
                    "need_similar_case": need,
                    "reason": payload.get("reason", ""),
                })
                return need
        except Exception:
            return False
