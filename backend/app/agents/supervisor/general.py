"""Supervisor 开放域联网问答路径与空证据升级（Mixin）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.messages import HumanMessage

from app.agents.harness.cancellation import CancelledByClientError, cancellation_scope
from app.agents.harness.stream_model_middleware import stream_emit
from app.agents.supervisor.budget import BudgetTracker, TerminationReason
from app.agents.supervisor.events import AgentEventCallbackHandler
from app.agents.supervisor.extraction import _extract_final_answer, _extract_general_sources
from app.core.langfuse import (
    a_route_scope,
    build_langchain_callback,
    child_trace_scope,
    flush_langfuse,
    update_observation,
)


class GeneralAnswerMixin:
    """开放域联网问答与空证据升级路径。"""

    def _answer_general(
        self,
        question: str,
        decision: Any,
        tracker: BudgetTracker,
        on_event: Any | None = None,
        on_delta: Any | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """开放域联网搜索回答：不携带 KB 上下文，构造与现有响应兼容的结构。

        参数说明：
            question: 用户问题（与本地知识库无关）。
            decision: classify_kb_relevance 的相关性判定结果。
            tracker: 预算计数器（写 budget 字段，保持响应协议一致）。
        返回：
            标准响应字典：route=general_chat、web_search=true。
        """
        if self.general_agent is not None:
            try:
                planned = self._run_general_agent(
                    question,
                    decision,
                    tracker,
                    on_event=on_event,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                )
                if planned is not None:
                    return planned
            except Exception as exc:
                if isinstance(exc, CancelledByClientError) or (
                    cancel_event is not None and cancel_event.is_set()
                ):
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
                        "warnings": ["客户端已断开，已停止开放域检索。"],
                        "counts": None,
                        "delegation_replies": [],
                        "matched_cases": [],
                        "forecast_summary": {},
                        "forecast_tips": [],
                    }
                    return self._finalize(
                        response,
                        {"route": "cancelled"},
                        tracker,
                        [],
                        TerminationReason.CANCELLED_BY_CLIENT.value,
                    )
                # 开放域图失败时继续走旧版单次联网回答，保证服务可用。
                pass

        answer = ""
        llm_used = False
        llm_status = "unavailable"
        with child_trace_scope(
            name="general_chat",
            as_type="chain",
            input={
                "question": question,
                "verdict": decision.verdict,
                "confidence": decision.confidence,
                "source": decision.source,
            },
        ) as span:
            if self._chat_available():
                try:
                    answer = self.chat.answer_general(question)
                    llm_used = bool(answer.strip())
                    llm_status = (
                        "called_with_web_search" if llm_used else "empty"
                    )
                except Exception as exc:
                    llm_status = f"web_search_failed:{type(exc).__name__}"
            update_observation(span, output={
                "llm_used": llm_used,
                "llm_status": llm_status,
                "answer_length": len(answer),
            })
        if not answer.strip():
            answer = (
                "抱歉，该问题与本地气象知识库无关，且联网搜索暂不可用。"
                "您可以询问山西省内的天气历史、个例分析、统计或预警信息。"
            )
        response = {
            "question": question,
            "answer": answer,
            "route": "general_chat",
            "llm_used": llm_used,
            "llm_status": llm_status,
            "web_search": True,
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": ["该问题与本地知识库无关，已启用联网搜索回答。"],
            "counts": None,
            "delegation_replies": [],
            "matched_cases": [],
            "forecast_summary": {},
            "forecast_tips": [],
        }
        slots = {"route": "general_chat", "relevance": decision.__dict__}
        runs = [{
            "type": "general_chat",
            "tool": "web_search",
            "agent": "supervisor",
            "reason": decision.reason,
        }]
        return self._finalize(response, slots, tracker, runs, "completed")

    def _run_general_agent(
        self,
        question: str,
        decision: Any,
        tracker: BudgetTracker,
        *,
        on_event: Any | None = None,
        on_delta: Any | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any] | None:
        """执行开放域规划 Agent，并实时转发规划、工具和回答事件。

        参数说明：
            question: 非本地知识库问题。
            decision: 相关性判定结果。
            tracker: 当前请求预算计数器。
            on_event: 可选实时 Agent 事件回调。
            on_delta: 可选最终回答增量回调。
        返回：
            标准响应字典；图未生成有效回答时返回 None 以触发旧路径回退。
        """
        tracker.check()
        tracker.steps += 1
        now = datetime.now(ZoneInfo("Asia/Shanghai"))
        task_text = (
            f"当前日期：{now.strftime('%Y-%m-%d')}\n"
            "当前时区：Asia/Shanghai\n"
            f"用户问题：{question}"
        )
        callbacks: list[Any] = []
        handler = build_langchain_callback(self.settings)
        if handler is not None:
            callbacks.append(handler)
        event_handler: AgentEventCallbackHandler | None = None
        if on_event is not None:
            event_handler = AgentEventCallbackHandler(on_event)
            callbacks.append(event_handler)
        with a_route_scope():
            with stream_emit(on_delta):
                with cancellation_scope(cancel_event):
                    result = self.general_agent.invoke(
                        {"messages": [HumanMessage(content=task_text)]},
                        config={"callbacks": callbacks},
                    )
        flush_langfuse()
        messages = result.get("messages") or []
        answer = _extract_final_answer(messages)
        if not answer.strip():
            return None
        runs = list(event_handler.events) if event_handler is not None else []
        tracker.model_calls += sum(
            1 for item in runs
            if item.get("type") == "generating" and item.get("status") == "completed"
        )
        tracker.tool_calls += sum(
            1 for item in runs
            if item.get("type") in {"plan", "tool"}
            and item.get("status") == "completed"
        )
        sources = _extract_general_sources(messages)
        response = {
            "question": question,
            "answer": answer,
            "route": "general_chat",
            "llm_used": True,
            "llm_status": "called_with_web_search",
            "web_search": True,
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [
                {
                    "citation_id": f"W{index}",
                    "title": source.get("title") or source.get("url") or "联网来源",
                    "url": source.get("url") or "",
                    "observed_at": source.get("observed_at") or "",
                    "evidence_type": "web",
                }
                for index, source in enumerate(sources[:12], start=1)
            ],
            "warnings": ["该问题与本地知识库无关，已启用联网搜索回答。"],
            "counts": None,
            "delegation_replies": [],
            "matched_cases": [],
            "forecast_summary": {},
            "forecast_tips": [],
        }
        slots = {
            "route": "general_chat",
            "relevance": decision.__dict__,
            "planner": "general_web_agent",
        }
        return self._finalize(response, slots, tracker, runs, "completed")

    def _upgrade_empty_to_web_search(
        self,
        response: dict[str, Any],
        slots: dict[str, Any],
    ) -> None:
        """知识库检索为空时升级联网搜索：追加回答段落，不替换领域结论。

        参数说明：
            response: 已合成的标准响应（llm_status=no_evidence）。
            slots: 意图槽位（原地更新 route 为 general_chat_upgraded）。
        """
        answer = ""
        llm_status = "unavailable"
        if self._chat_available():
            try:
                answer = self.chat.answer_general(response.get("question") or "")
                llm_status = (
                    "called_with_web_search" if answer.strip() else "empty"
                )
            except Exception as exc:
                llm_status = f"web_search_failed:{type(exc).__name__}"
        if not answer.strip():
            response["warnings"].append("知识库未检索到相关记录，且联网搜索暂不可用。")
            return
        base = str(response.get("answer") or "").strip()
        response["answer"] = (
            base + "\n\n---\n\n### 联网搜索补充\n\n" + answer.strip()
            if base else answer.strip()
        )
        response["llm_status"] = llm_status
        response["web_search"] = True
        response["route"] = "general_chat_upgraded"
        slots["route"] = "general_chat_upgraded"
        response["warnings"].append("知识库未检索到相关记录，已启用联网搜索补充回答。")
        response.setdefault("agent_runs", []).append({
            "type": "general_chat_upgraded",
            "tool": "web_search",
            "agent": "supervisor",
            "reason": "KB 检索为空，升级联网搜索",
        })
