"""主 Agent（Supervisor）ReAct 调度：快速路径 + 串行升级 + 早停 + 降级。

调度顺序固定 PG → Milvus → Object；任一环节证据充分即早停，
预算超限或异常时降级回确定性单轮管线（服务不挂）。
"""

from __future__ import annotations

import ast
import contextvars
import json
import logging
import queue
import re
import threading
import uuid
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.supervisor.budget import (
    AgentBudget,
    BudgetTermination,
    BudgetTracker,
    TerminationReason,
)
from app.agents.supervisor.converters import elapsed_ms, merge_cases, merge_chunks, merge_images
from app.agents.supervisor.dispatch import (
    dispatch_milvus,
    dispatch_object,
    dispatch_pg,
    slots_from_intent,
)
from app.agents.supervisor.evidence import judge_evidence_sufficient
from app.agents.supervisor.state import AgentState
from app.agents.harness.progress_bridge import reset_progress_sink, set_progress_sink
from app.agents.harness.stream_model_middleware import stream_emit
from app.agents.harness.cancellation import CancelledByClientError, cancellation_scope
from app.core.langfuse import (
    a_route_scope,
    build_langchain_callback,
    child_trace_scope,
    current_request_id,
    flush_langfuse,
    root_trace_scope,
    attach_request_config,
    set_request_id,
    set_trace_tags,
    update_observation,
)
from app.observability.metrics import (
    record_budget_termination,
    record_fallback,
    record_route,
)
from app.services.feedback.guidance import render_session_guidance
from app.services.query.intent import (
    has_explicit_similar_semantics,
    has_implicit_similar_signal,
    parse_query_intent,
)
from app.services.query.relevance import classify_kb_relevance
from app.services.query.models import CountEvidence, CountGroup, RetrievalResult
from app.services.query.qa import QuestionAnswerAgent, verify_answer_against_evidence
from app.services.query.qa_evidence import MAX_CASES_IN_CONTEXT
from app.services.query.retrieval import QueryRetrievalService

LOGGER = logging.getLogger("uvicorn.error")


# 第二层：Deep Agent 图执行期实时事件。langchain 工具回调在 write_todos/task/
# 子 Agent 内部工具调用开始/结束时都会触发，我们把它们转成与最终 agent_runs
# 同构的记录（type=plan/delegate/tool），供 SSE 逐步推送到前端执行流面板。
class AgentEventCallbackHandler(BaseCallbackHandler):
    """收集 Deep Agent 图执行期的工具事件并实时推送。

    参数说明：
        emit: 可选回调，收到一条 agent_event 记录时调用（流式场景推到 SSE 队列）；
              None 时仅收集到 events 列表。
    事件记录字段：
        event_id: 工具调用 run_id（同一工具的 running/completed 用同一 id 去重）；
        type: plan / delegate / tool；
        tool: 工具名；agent: 执行主体（supervisor 或子 Agent 名）；
        status: running / completed。
    """

    def __init__(self, emit: Any | None = None) -> None:
        self._emit = emit
        self.events: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}

    def _push(self, record: dict[str, Any]) -> None:
        """按 event_id 去重写入 events（running 原地更新为 completed）并实时推送。"""
        event_id = record.get("event_id") or ""
        if event_id and event_id in self._by_id:
            idx = self.events.index(self._by_id[event_id])
            self.events[idx] = record
        else:
            self.events.append(record)
            if event_id:
                self._by_id[event_id] = record
        if self._emit:
            self._emit(record)

    def on_tool_start(self, serialized, input_str, **kwargs) -> None:
        """工具开始：发出 running 事件。"""
        name = str(serialized.get("name") or "")
        if not name:
            return
        run_id = str(kwargs.get("run_id") or "")
        inputs = _parse_callback_inputs(kwargs.get("inputs") or input_str)
        metadata = kwargs.get("metadata") or {}
        agent = _callback_agent_label(metadata.get("lc_agent_name") or "")
        if name == "write_todos":
            record = {
                "event_id": run_id, "type": "plan", "tool": "write_todos",
                "todos": inputs, "agent": agent, "status": "running",
            }
        elif name == "task":
            record = {
                "event_id": run_id, "type": "delegate", "tool": "task",
                "agent": str(inputs.get("subagent_type") or inputs.get("agent") or ""),
                "task": str(inputs.get("description") or inputs.get("task") or ""),
                "status": "running",
            }
        else:
            record = {
                "event_id": run_id, "type": "tool", "tool": name,
                "args": _summarize_run_args(dict(inputs)),
                "agent": agent, "status": "running",
            }
        self._push(record)

    def on_tool_end(self, output, **kwargs) -> None:
        """工具结束：同一 event_id 原地更新为 completed。"""
        run_id = str(kwargs.get("run_id") or "")
        record = self._by_id.get(run_id)
        if record is None:
            return
        self._push({**record, "status": "completed"})

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        """LLM 生成开始：发出 generating running 事件（B3，消除长生成静止感）。

        参数说明：
            serialized: 模型序列化信息（本回调不使用）。
            prompts: 提示词列表（本回调不落事件体，避免上下文膨胀）。
            kwargs: langchain 回调关键字，含 run_id / metadata。
        """
        run_id = str(kwargs.get("run_id") or "")
        if not run_id:
            return
        metadata = kwargs.get("metadata") or {}
        agent = _callback_agent_label(metadata.get("lc_agent_name") or "")
        self._push({
            "event_id": run_id, "type": "generating", "tool": "llm",
            "agent": agent, "status": "running",
        })

    def on_llm_end(self, response, **kwargs) -> None:
        """LLM 生成结束：同一 event_id 原地更新为 completed。"""
        run_id = str(kwargs.get("run_id") or "")
        record = self._by_id.get(run_id)
        if record is None:
            return
        self._push({**record, "status": "completed"})


def _parse_callback_inputs(value: Any) -> dict[str, Any]:
    """把回调 inputs（dict 或 Python 字面量字符串）解析为 dict。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _callback_agent_label(lc_agent_name: str) -> str:
    """把 lc_agent_name 归一化为面板可读的 agent 标签。"""
    name = str(lc_agent_name or "")
    if not name or name == "risk_supervisor_deep_agent":
        return "supervisor"
    return name


def _emit_llm_event(
    on_event: Any | None,
    event_id: str,
    status: str,
    agent: str = "supervisor",
) -> None:
    """向 SSE 推送主 Agent 调用模型的 generating 事件（快速/循环路径可见）。

    说明：
        快速路径/确定性短路的合成阶段不走 Deep 图，langchain 回调不会触发
        on_llm_start/end，这里手动补发 generating 事件，让执行流面板
        能看到“主 Agent 调用模型生成回答”这一行（running → completed 同 id 去重）。
    参数说明：
        on_event: 可选实时事件回调；None 时静默返回。
        event_id: 事件唯一 id（同一模型的 running/completed 用同一 id 去重）。
        status: running / completed。
        agent: 执行主体，默认 supervisor（主 Agent）。
    """
    if on_event is None:
        return
    on_event({
        "event_id": event_id,
        "type": "generating",
        "tool": "llm",
        "agent": agent,
        "status": status,
    })


class SupervisorAgent:
    """Supervisor 主 Agent：持有预算，调度三个存储子 Agent 并合成回答。

    参数说明：
        settings: 项目配置（含预算字段）。
        retrieval: 确定性检索服务（快速路径与降级路径）。
        qa: 证据约束问答 Agent（最终合成复用其 synthesize 方法）。
        pg_agent/milvus_agent/object_agent: 三个存储子 Agent。
        budget: AgentBudget；为空时从 settings 读取。
    """

    def __init__(
        self,
        settings: Any,
        retrieval: QueryRetrievalService,
        qa: QuestionAnswerAgent,
        pg_agent: Any,
        milvus_agent: Any,
        object_agent: Any,
        budget: AgentBudget | None = None,
        deep_agent: Any | None = None,
        ab_router: Any | None = None,
        chat: Any | None = None,
        session_persistence: Any | None = None,
        conversation_memory: Any | None = None,
        memory_service: Any | None = None,
        general_agent: Any | None = None,
        idempotency_registry: Any | None = None,
    ) -> None:
        self.settings = settings
        self.retrieval = retrieval
        self.qa = qa
        self.pg_agent = pg_agent
        self.milvus_agent = milvus_agent
        self.object_agent = object_agent
        self.budget = budget or AgentBudget.from_settings(settings)
        # Deep Agents 生产级 harness（CompiledStateGraph）；None 表示走确定性循环。
        self.deep_agent = deep_agent
        # 阶段7 A/B 路由：按 request_id 分桶选择 A/B 版 Deep Agent（未启用时恒走 A）。
        self.ab_router = ab_router
        # 聊天客户端：用于 LLM 意图分类兜底（规则未命中时判断是否相似个例）。
        self.chat = chat
        # 开放域联网主 Agent：处理非本地知识库问题，支持 write_todos 与独立搜索。
        self.general_agent = general_agent
        # 查询幂等注册表：Redis 优先，进程内存降级。
        self.idempotency_registry = idempotency_registry
        # P2 会话持久化：Redis 写缓冲 + 异步 flush PG；None 表示不落库。
        self.session_persistence = session_persistence
        # P3 短期记忆：按 user_id 构造 ConversationMemoryManager 的工厂；None 表示不启用。
        self.conversation_memory = conversation_memory
        # P4 长期记忆：按 user_id 构造 MemoryService 的工厂（画像缓存 + PG + Milvus）。
        self.memory_service = memory_service

    def answer(
        self,
        question: str,
        filters: Any | None = None,
        top_k: int = 10,
        request_id: str = "",
        on_event: Any | None = None,
        on_delta: Any | None = None,
        session_id: str | None = None,
        user_id: str = "anonymous",
        idempotency_key: str | None = None,
        regenerate_from_message_id: int | None = None,
        regeneration_instruction: str = "",
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """执行一次 Supervisor 调度的问答（Langfuse trace 包装）。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters，显式覆盖文本推断。
            top_k: 检索候选数。
            request_id: HTTP 请求贯穿 ID；为空时使用 middleware 注入的上下文 ID。
            on_event: 可选实时事件回调；流式场景由 stream_answer 传入，把
                      Deep Agent 执行步骤逐步推给 SSE。
            on_delta: 可选回答增量回调；普通/agent-loop 路径合成阶段
                      边生成边回调文本片段（真流式），None 时保持全量生成。
            session_id: 会话编号；为空或不属于当前用户时自动创建新会话。
            user_id: 当前用户编号（匿名联调时为 anonymous）。
            idempotency_key: 可选幂等键；同一用户重复提交时直接返回首次结果。
            regenerate_from_message_id: 可选；重新生成时目标助手消息编号，后端找回原问题。
            regeneration_instruction: 可选；重新生成附加指令，仅约束本次生成。
            cancel_event: 可选 threading.Event；客户端断开后用于取消后续步骤。
        返回：
            与 QuestionAnswerAgent 兼容的响应结构，并新增
            agent_runs / slots / termination_reason / budget / session_id 字段。
        """
        if request_id:
            set_request_id(request_id)
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        idempotency_claimed = False
        if idempotency_key and self.idempotency_registry is not None:
            idempotency_claimed = self.idempotency_registry.claim(
                idempotency_key,
                str(user_id),
                run_id=run_id,
                session_id=str(session_id or ""),
            )
            if not idempotency_claimed:
                cached = self.idempotency_registry.lookup(
                    idempotency_key, str(user_id)
                )
                return self._duplicate_response(question, cached)
        # P2：解析会话归属（校验/创建）。
        resolved_session_id = self._resolve_session(session_id, user_id, question)
        # P3 重新生成：解析原问题与版本组元数据；目标不存在时回退最近用户问题。
        regeneration_meta: dict[str, Any] = {}
        if regenerate_from_message_id and resolved_session_id and self.session_persistence is not None:
            try:
                regeneration_meta = self._resolve_regeneration(
                    self.session_persistence.session_store_for(user_id),
                    resolved_session_id,
                    int(regenerate_from_message_id),
                    regeneration_instruction,
                )
                if regeneration_meta.get("question"):
                    question = str(regeneration_meta["question"])
            except Exception as exc:  # noqa: BLE001 - 重生成目标异常时降级普通问答
                LOGGER.warning("[regenerate] 解析重生成上下文失败: %s", exc)
                if resolved_session_id:
                    try:
                        recent = self.session_persistence.session_store_for(
                            user_id
                        ).previous_user_message(resolved_session_id)
                        if recent:
                            question = str(recent.get("content") or "")
                    except Exception as inner_exc:  # noqa: BLE001
                        LOGGER.warning("[regenerate] 回退最近问题失败: %s", inner_exc)
        # P3：读取会话短期记忆包（Redis 优先、PG 回源；异常降级为空包）。
        # 重新生成时只保留旧回答之前的轮次，避免旧回答及其后续内容污染本次生成。
        memory_packet: dict[str, Any] = {}
        if resolved_session_id and self.conversation_memory is not None:
            try:
                if regeneration_meta.get("regenerated_from_message_id"):
                    memory_packet = (
                        self.conversation_memory(str(user_id)).context_before_message(
                            resolved_session_id,
                            int(regeneration_meta["regenerated_from_message_id"]),
                        )
                        or {}
                    )
                else:
                    memory_packet = (
                        self.conversation_memory(str(user_id)).build_context(resolved_session_id)
                        or {}
                    )
            except Exception as exc:  # noqa: BLE001 - 记忆读取失败不阻塞问答
                LOGGER.warning("[memory] 读取会话记忆失败: %s", exc)
        # P4：读取长期记忆画像文本；重新生成时不注入，避免旧回答之后的新画像混入。
        if self.memory_service is not None and not regeneration_meta:
            try:
                profile_text = (
                    self.memory_service(str(user_id)).context_text_for_user(str(user_id))
                    or ""
                )
                if profile_text:
                    memory_packet["profile_text"] = profile_text
            except Exception as exc:  # noqa: BLE001 - 记忆读取失败不阻塞问答
                LOGGER.warning("[memory] 读取长期记忆失败: %s", exc)
        # P5：读取会话级临时反馈要求（"需要改进"反馈归一化后的低权限回答要求）。
        if resolved_session_id and self.session_persistence is not None:
            try:
                store = self.session_persistence.session_store_for(user_id)
                guidances = store.list_feedback_guidances(resolved_session_id)
                guidance_text = render_session_guidance(guidances)
                if guidance_text:
                    memory_packet["guidance_text"] = guidance_text
            except Exception as exc:  # noqa: BLE001 - 反馈要求读取失败不阻塞问答
                LOGGER.warning("[feedback] 读取会话反馈要求失败: %s", exc)
        # P3：本次重新生成的附加指令一并注入（仅影响本次回答质量）。
        if regeneration_meta.get("regeneration_instruction"):
            memory_packet["regeneration_instruction"] = regeneration_meta[
                "regeneration_instruction"
            ]
        # P2：用户消息直写 PG 并取回 message_id（版本组与记忆回填需要）。
        # 重新生成复用原用户消息，不重复写入。
        user_message_id: int | None = None
        if resolved_session_id and self.session_persistence is not None and not regeneration_meta:
            try:
                saved = self.session_persistence.session_store_for(user_id).add_message(
                    resolved_session_id, "user", question
                )
                user_message_id = int(saved.get("message_id") or 0) or None
            except Exception as exc:  # noqa: BLE001 - 持久化失败不阻塞问答
                LOGGER.warning("[session] 用户消息直写失败: %s", exc)
        partial_parts: list[str] = []

        def record_delta(text: str) -> None:
            """累计已展示文本并继续向 SSE 转发。"""
            partial_parts.append(str(text))
            if on_delta is not None:
                on_delta(text)

        with root_trace_scope(
            name="supervisor_query",
            trace_id=request_id or None,
            input={
                "question": question,
                "filters": filters.to_dict() if filters else None,
            },
            metadata={"entry": "api.query"},
        ) as root:
            attach_request_config(root)
            try:
                response = self._answer_impl(
                    question, filters, top_k, on_event=on_event, on_delta=record_delta,
                    memory_packet=memory_packet,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                if idempotency_claimed and idempotency_key:
                    self.idempotency_registry.fail(
                        idempotency_key,
                        str(user_id),
                        run_id=run_id,
                        session_id=resolved_session_id,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                update_observation(
                    root,
                    output={"error": f"{type(exc).__name__}: {exc}"},
                    level="ERROR",
                )
                raise
            else:
                update_observation(root, output={
                    "termination_reason": response.get("termination_reason"),
                    "budget": response.get("budget"),
                    "slots": response.get("slots"),
                    "agent_runs": response.get("agent_runs"),
                    "answer_length": len(response.get("answer") or ""),
                    "route": response.get("route"),
                })
                # 打 trace 标签（列表页 Tags 列可见）。
                tags = []
                if response.get("route"):
                    tags.append(f"route:{response['route']}")
                if response.get("termination_reason"):
                    tags.append(f"termination:{response['termination_reason']}")
                if resolved_session_id:
                    tags.append(f"session:{resolved_session_id}")
                tags.append(f"user:{user_id}")
                set_trace_tags(tags)
        if cancel_event is not None and cancel_event.is_set():
            response["termination_reason"] = "cancelled_by_client"
            response["partial"] = True
            partial_answer = "".join(partial_parts).strip()
            if partial_answer:
                response["answer"] = partial_answer
            response.setdefault("warnings", []).append(
                "客户端已断开，本次回答仅保留已生成的部分内容。"
            )
        # P2：回答结束后落 assistant 消息 + agent_run 记录（异常隔离）。
        run_status = (
            "cancelled"
            if response.get("termination_reason") == "cancelled_by_client"
            else "completed"
        )
        persisted: dict[str, Any] = {}
        if resolved_session_id and self.session_persistence is not None:
            try:
                persisted = self._persist_turn(
                    resolved_session_id,
                    user_id,
                    question,
                    request_id,
                    response,
                    run_id=run_id,
                    status=run_status,
                    user_message_id=user_message_id,
                    regeneration_meta=regeneration_meta or None,
                )
            except Exception as exc:  # noqa: BLE001 - 持久化失败不阻塞回答
                LOGGER.warning("[session] 回答落库失败: %s", exc)
        # P3：把本轮消息编号与版本元数据回填响应（SSE done 与前端消息操作需要）。
        response["user_message_id"] = (
            persisted.get("user_message_id")
            or regeneration_meta.get("source_user_message_id")
        )
        response["assistant_message_id"] = persisted.get("assistant_message_id")
        if regeneration_meta:
            response["version_group_id"] = regeneration_meta.get("version_group_id") or ""
            response["version"] = int(regeneration_meta.get("version") or 1)
            response["regenerated_from_message_id"] = regeneration_meta.get(
                "regenerated_from_message_id"
            )
            response["regeneration_instruction"] = (
                regeneration_meta.get("regeneration_instruction") or ""
            )
            response["source_user_message_id"] = regeneration_meta.get(
                "source_user_message_id"
            )
        else:
            response["version_group_id"] = (
                f"user-{response.get('user_message_id')}"
                if response.get("user_message_id")
                else ""
            )
            response["version"] = 1
            response["source_user_message_id"] = response.get("user_message_id")
        # P3：把本轮问答写入会话短期记忆（重新生成不新增轮次，避免同一问题出现多轮）。
        if (
            resolved_session_id
            and self.conversation_memory is not None
            and not regeneration_meta
        ):
            try:
                self._persist_memory(
                    resolved_session_id,
                    user_id,
                    question,
                    run_id,
                    response,
                    user_message_id=persisted.get("user_message_id"),
                    assistant_message_id=persisted.get("assistant_message_id"),
                )
            except Exception as exc:  # noqa: BLE001 - 记忆写入失败不阻塞回答
                LOGGER.warning("[memory] 写入会话记忆失败: %s", exc)
        # P4：从本轮用户消息提取长期记忆候选（偏好/区域/习惯）并落 PG。
        if self.memory_service is not None:
            try:
                self._ingest_long_term_memory(resolved_session_id, user_id, question)
            except Exception as exc:  # noqa: BLE001 - 长期记忆写入失败不阻塞回答
                LOGGER.warning("[memory] 写入长期记忆候选失败: %s", exc)
        response["session_id"] = resolved_session_id
        response["run_id"] = run_id
        if idempotency_claimed and idempotency_key:
            self.idempotency_registry.complete(
                idempotency_key,
                str(user_id),
                run_id=run_id,
                session_id=resolved_session_id,
                response=response,
                status=run_status,
            )
        record_route(str(response.get("route") or "other"))
        return response

    def _duplicate_response(
        self,
        question: str,
        cached: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """把幂等命中转换为兼容响应，不执行检索或模型调用。

        参数说明：
            question: 当前重复提交的问题。
            cached: 幂等注册表记录的首次请求信息。
        返回：
            completed 时返回首次响应快照；running/failed 时返回明确状态。
        """
        entry = dict(cached or {})
        status = str(entry.get("status") or "unknown")
        snapshot = entry.get("response")
        if status == "completed" and isinstance(snapshot, dict):
            result = dict(snapshot)
            result["question"] = question
            result["duplicate"] = True
            result["session_id"] = (
                entry.get("session_id") or result.get("session_id") or ""
            )
            result["run_id"] = entry.get("run_id") or result.get("run_id") or ""
            result["termination_reason"] = (
                result.get("termination_reason") or "completed"
            )
            record_route("duplicate")
            return result
        message = (
            "该请求正在处理中，已通过幂等键去重，请稍后查询原会话结果。"
            if status == "running"
            else "该幂等键对应的请求此前未成功完成，请使用新的幂等键重试。"
        )
        result = {
            "question": question,
            "answer": message,
            "route": "duplicate",
            "llm_used": False,
            "llm_status": f"idempotency_{status}",
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [message],
            "counts": None,
            "delegation_replies": [],
            "matched_cases": [],
            "forecast_summary": {},
            "forecast_tips": [],
            "session_id": str(entry.get("session_id") or ""),
            "run_id": str(entry.get("run_id") or ""),
            "duplicate": True,
            "termination_reason": f"idempotency_{status}",
            "slots": {"route": "duplicate"},
            "agent_runs": [],
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }
        record_route("duplicate")
        return result

    def _resolve_session(
        self,
        session_id: str | None,
        user_id: str,
        question: str,
    ) -> str:
        """解析/创建会话：校验归属并回填可用 session_id。

        参数说明：
            session_id: 请求携带的会话编号，可能为空。
            user_id: 当前用户编号。
            question: 用户问题（用于自动生成会话标题）。
        返回：
            可用的会话编号；未配置持久化时原样透传请求值。
        """
        if self.session_persistence is None:
            return session_id or ""
        store = self.session_persistence.session_store_for(user_id)
        if session_id:
            try:
                if store.get_session(session_id) is not None:
                    return session_id
            except Exception as exc:  # noqa: BLE001 - 校验失败按新会话处理
                LOGGER.warning("[session] 会话校验失败: %s", exc)
        # 无 session_id 或不属于当前用户：新建会话，标题取问题前 20 字。
        title = (str(question or "").strip()[:20]) or "新会话"
        try:
            created = store.create_session(title=title)
            return str(created.get("session_id") or "")
        except Exception as exc:  # noqa: BLE001 - 建会话失败返回空（不落库）
            LOGGER.warning("[session] 创建会话失败: %s", exc)
            return ""

    def _resolve_regeneration(
        self,
        store: Any,
        session_id: str,
        target_message_id: int,
        instruction: str,
    ) -> dict[str, Any]:
        """解析重新生成的目标回答、原问题与版本组信息。

        参数说明：
            store: 绑定当前用户的会话仓储。
            session_id: 会话编号。
            target_message_id: 目标助手消息编号。
            instruction: 重新生成附加指令（可选）。
        返回：
            {question, source_user_message_id, version_group_id, version,
             regenerated_from_message_id, regeneration_instruction}；
            目标不存在或找不到原问题时抛出 ValueError。
        """
        target = store.get_message(session_id, int(target_message_id))
        if target is None or str(target.get("role") or "") != "assistant":
            raise ValueError("目标助手消息不存在")
        target_metadata = dict(target.get("metadata") or {})
        source_user_message_id = int(
            target_metadata.get("source_user_message_id") or 0
        )
        source_user = (
            store.get_message(session_id, source_user_message_id)
            if source_user_message_id
            else None
        )
        if not source_user or str(source_user.get("role") or "") != "user":
            source_user = store.previous_user_message(
                session_id, int(target_message_id)
            )
        if not source_user:
            raise ValueError("找不到这条回答对应的原问题")
        source_user_message_id = int(source_user.get("message_id") or 0)
        version_group_id = str(
            target_metadata.get("version_group_id")
            or f"user-{source_user_message_id}"
        )
        versions = [
            int((item.get("metadata") or {}).get("version") or 1)
            for item in store.list_messages(session_id)
            if str((item.get("metadata") or {}).get("version_group_id") or "")
            == version_group_id
        ]
        return {
            "question": str(source_user.get("content") or ""),
            "source_user_message_id": source_user_message_id or None,
            "version_group_id": version_group_id,
            "version": max(versions or [1]) + 1,
            "regenerated_from_message_id": int(target_message_id),
            "regeneration_instruction": str(instruction or "").strip(),
        }

    def _persist_turn(
        self,
        session_id: str,
        user_id: str,
        question: str,
        request_id: str,
        response: dict[str, Any],
        *,
        run_id: str,
        status: str,
        user_message_id: int | None = None,
        regeneration_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """把一轮问答的 assistant 消息与 agent_run 落库，并返回本轮消息编号。

        参数说明：
            session_id: 已解析的会话编号。
            user_id: 当前用户编号。
            question: 用户问题（重生成时为原问题）。
            request_id: Langfuse trace 贯穿 ID（写入 agent_runs.trace_id）。
            response: _answer_impl 的完整响应字典。
            run_id: 本轮预先分配的运行编号，供幂等与取消状态复用。
            status: completed / cancelled 等终态。
            user_message_id: 本轮用户消息的 PG 编号（普通问答已直写回）。
            regeneration_meta: 重新生成元数据（非空时写入版本组字段）。
        返回：
            {run_id, user_message_id, assistant_message_id}；任一环节失败时对应
            编号为 None，不抛异常（持久化失败不阻塞回答）。
        """
        metadata: dict[str, Any] = {}
        for key in (
            "citations", "agent_runs", "web_search", "delegation_replies",
            "matched_cases", "forecast_summary", "forecast_tips",
            "route", "llm_status", "termination_reason",
        ):
            value = response.get(key)
            if value:
                metadata[key] = value
        if response.get("partial"):
            metadata["partial"] = True
        # P3：版本组元数据（普通回答 user-{用户消息} 组 version=1；重生成续接原组版本）。
        if regeneration_meta:
            metadata["regenerated_from_message_id"] = regeneration_meta.get(
                "regenerated_from_message_id"
            )
            metadata["regeneration_instruction"] = (
                regeneration_meta.get("regeneration_instruction") or ""
            )
            metadata["source_user_message_id"] = regeneration_meta.get(
                "source_user_message_id"
            )
            metadata["version_group_id"] = (
                regeneration_meta.get("version_group_id") or ""
            )
            metadata["version"] = int(regeneration_meta.get("version") or 1)
        else:
            metadata.update(
                {
                    "regenerated_from_message_id": None,
                    "regeneration_instruction": "",
                    "source_user_message_id": user_message_id,
                    "version_group_id": (
                        f"user-{user_message_id}" if user_message_id else ""
                    ),
                    "version": 1,
                }
            )
        self.session_persistence.pending_message(
            user_id, session_id, "assistant",
            response.get("answer") or "", metadata,
        )
        evidence = {
            "cases": response.get("cases") or [],
            "chunks": response.get("chunks") or [],
            "images": response.get("images") or [],
        }
        self.session_persistence.pending_agent_run(
            user_id=user_id,
            session_id=session_id,
            run_id=run_id,
            agent_type="supervisor",
            question=question,
            answer=response.get("answer") or "",
            trace_id=request_id or None,
            evidence=evidence,
            metadata=metadata,
            status=status,
        )
        # P3：轮次结束立即落库取回 assistant message_id（SSE done 与消息操作需要），
        # 同时保留后台兜底 flush（flush_turn 失败时稍后重试）。
        ids: dict[str, Any] = {}
        try:
            ids = self.session_persistence.flush_turn(user_id, session_id) or {}
        except Exception as exc:  # noqa: BLE001 - 立即落库失败不阻塞回答
            LOGGER.warning("[session] 轮次立即落库失败: %s", exc)
        self.session_persistence.schedule_flush(user_id, session_id)
        return {
            "run_id": run_id,
            "user_message_id": ids.get("user_message_id") or user_message_id,
            "assistant_message_id": ids.get("assistant_message_id"),
        }

    def _persist_memory(
        self,
        session_id: str,
        user_id: str,
        question: str,
        run_id: str,
        response: dict[str, Any],
        *,
        user_message_id: int | None = None,
        assistant_message_id: int | None = None,
    ) -> None:
        """把本轮问答写入会话短期记忆（case_refs 独立保留，支持跨轮指代）。

        参数说明：
            session_id: 会话编号。
            user_id: 当前用户编号。
            question: 用户问题。
            run_id: 本轮运行记录编号（幂等去重用）。
            response: _answer_impl 的完整响应字典。
            user_message_id: 本轮用户消息编号（重新生成时可回读原问题轮次）。
            assistant_message_id: 本轮助手消息编号（记忆覆盖游标用）。
        """
        turn = {
            "user_message_id": user_message_id or 0,
            "assistant_message_id": assistant_message_id or 0,
            "question": question,
            "answer": response.get("answer") or "",
            "agent_type": "supervisor",
            "intent": response.get("route") or "",
            "retrieval_mode": response.get("route") or "",
            "case_refs": self._extract_memory_case_refs(response),
            "conditions": {},
            "run_id": run_id,
        }
        self.conversation_memory(str(user_id)).refresh(session_id, turn)

    def _ingest_long_term_memory(
        self,
        session_id: str | None,
        user_id: str,
        question: str,
    ) -> None:
        """从用户消息提取长期记忆候选并落 PG（Redis 画像缓存联动失效）。

        LLM 结构化提取启用后，本方法作为 legacy 兼容路径不再同步执行：
        画像改由切会话/空闲定时/兜底扫描时异步调用大模型提取（避免在
        弹窗同时出现"一句话 legacy 候选"与"结构化画像行"两套重复数据）。

        参数说明：
            session_id: 会话编号（为空时跳过）。
            user_id: 当前用户编号。
            question: 用户问题文本。
        """
        if not session_id:
            return
        # 结构化提取启用时，legacy 规则提取让位给异步 LLM 提取（防重复画像行）。
        if bool(getattr(self.settings, "memory_extract_enabled", True)):
            return
        service = self.memory_service(str(user_id))
        candidates = service.extract_candidates(
            user_id=user_id,
            session_id=session_id,
            messages=[{"role": "user", "content": question}],
        )
        if candidates:
            service.ingest_candidates(user_id, candidates)

    def _extract_memory_case_refs(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        """从响应中提取去重后的个例引用（cases 与 matched_cases 合并）。

        参数说明：
            response: _answer_impl 的完整响应字典。
        返回：
            个例引用列表（case_id/title/date_range/disaster_types/…）。
        """
        items: list[Any] = []
        items.extend(response.get("cases") or [])
        items.extend(response.get("matched_cases") or [])
        refs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            ref = _case_ref_dict(item)
            if ref and ref.get("case_id") not in seen:
                seen.add(ref["case_id"])
                refs.append(ref)
        return refs

    def _answer_impl(
        self,
        question: str,
        filters: Any | None = None,
        top_k: int = 10,
        on_event: Any | None = None,
        on_delta: Any | None = None,
        memory_packet: dict[str, Any] | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """执行一次 Supervisor 调度的问答（不建 trace，供 answer 包装调用）。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters，显式覆盖文本推断。
            top_k: 检索候选数。
            on_event: 可选实时事件回调，透传给 Deep/AgentLoop 执行路径。
        返回：
            与 QuestionAnswerAgent 兼容的响应结构，并新增
            agent_runs / slots / termination_reason / budget 字段。
        """
        tracker = BudgetTracker(
            self.budget,
            cancel_event=cancel_event,
        )
        # P3：相关性闸门——与本地知识库无关的问题直接走联网搜索，
        # 不触发任何 KB 检索/意图解析/子 Agent 委派。
        with child_trace_scope(
            name="relevance_gate",
            as_type="chain",
            input={"question": question},
        ) as span:
            decision = classify_kb_relevance(
                question,
                self.chat,
                getattr(self.settings, "dashscope_supervisor_model", ""),
            )
            update_observation(span, output={
                "verdict": decision.verdict,
                "confidence": decision.confidence,
                "reason": decision.reason,
                "source": decision.source,
            })
        if decision.verdict == "unrelated" and self.settings.web_search_enabled:
            return self._answer_general(
                question,
                decision,
                tracker,
                on_event=on_event,
                on_delta=on_delta,
                cancel_event=cancel_event,
            )
        intent = parse_query_intent(
            question,
            explicit_filters=filters,
            top_k=top_k,
            memory=memory_packet or None,
        )
        slots = slots_from_intent(intent)
        # P3：把记忆包挂到槽位上，供 _compose_deep_task 渲染「历史上下文」段。
        if memory_packet:
            slots["memory_packet"] = memory_packet
        # M1：规则层未判定相似个例、但问题含隐式研判信号（实况描述/分析/预警等）时，
        # 用 LLM 意图分类兜底，让"当前灾害实况 + 帮我分析并作出预警"类问题进入相似个例管线。
        if slots.get("route") != "similar_cases" and has_implicit_similar_signal(question):
            if self._classify_similar_intent(question):
                slots["route"] = "similar_cases"
                slots["similar_intent_source"] = "llm_classifier"
        fast: RetrievalResult | None = None
        # 计数类问题需要两阶段（PG 计数 + Milvus 原文详情），直接进入 Agent 循环。
        if not slots.get("count_question"):
            try:
                fast = self.retrieval.retrieve(question, filters=filters, top_k=top_k)
            except Exception as exc:
                slots["fast_path_error"] = f"{type(exc).__name__}: {exc}"
        # P1（2026-11-23 修复）：相似个例“库内存在性”门禁补充跨轮记忆信号。
        # 当用户指代上一轮已定位的库内个例（memory_case_refs 中
        # reference_type=knowledge_case）且无显式“找相似”语义时，说明描述的是
        # 库内已有过程（如“1-3 日雨雪天气过程”），应降级为普通库内分析，
        # 不委派相似个例匹配。该信号不依赖 prepass 结果，故独立于 fast 分支执行。
        memory_refs = slots.get("memory_case_refs") or []
        memory_kb_hit = [
            ref for ref in memory_refs
            if (ref.get("reference_type") or "") == "knowledge_case"
        ]
        if (
            slots.get("route") == "similar_cases"
            and not has_explicit_similar_semantics(question)
            and memory_kb_hit
        ):
            slots["route"] = "agent_loop"
            slots["similar_intent_source"] = "memory_in_kb_downgraded"
            slots["similar_downgrade_reason"] = (
                "上一轮记忆已定位知识库个例，转为库内分析，不触发相似个例匹配"
            )
        if fast is not None:

            # 3 修复：相似个例"库内存在性"门禁。相似个例匹配只服务于
            # "不在知识库中的当前/新灾害过程"；若用户给了具体日期/年份锚点
            # 且预检 PG 精确命中库内个例（reference_cases 非空），说明描述的是
            # 库内已有过程，降级为普通库内分析，不委派相似个例匹配。
            if (
                slots.get("route") == "similar_cases"
                and not has_explicit_similar_semantics(question)
                and (
                    slots.get("year")
                    or slots.get("start_date")
                    or slots.get("end_date")
                    or slots.get("start_month_day")
                )
                and slots.get("similar_intent_source") != "memory_in_kb_downgraded"
                and fast.reference_cases
            ):
                slots["route"] = "agent_loop"
                slots["similar_intent_source"] = "in_kb_downgraded"
                slots["similar_downgrade_reason"] = (
                    "预检已命中知识库个例（含具体日期/年份锚点），"
                    "转为库内分析，不触发相似个例匹配"
                )
                # 以预检命中的库内个例（reference_cases）作为目标证据，
                # 丢弃相似候选（cases），避免相似结果污染库内分析。
                fast = RetrievalResult(
                    question=fast.question,
                    route="agent_loop",
                    filters=fast.filters,
                    reference_cases=[],
                    cases=list(fast.reference_cases),
                    chunks=list(fast.chunks),
                    images=list(fast.images),
                    warnings=list(fast.warnings),
                )
            try:
                tracker.check()
            except BudgetTermination as exc:
                return self._degrade(
                    question, filters, top_k, slots, tracker, [],
                    exc.termination_reason,
                )
            sufficient, _reason = judge_evidence_sufficient(
                slots, fast.cases, fast.chunks
            )
            # 含比较语义（multi_target）或存在未覆盖时间目标时，即使预检命中
            # 也不短路，交给主 Agent 用 write_todos 拆成多个子任务再对比。
            if sufficient and not _needs_deep_agent(slots, question):
                with child_trace_scope(
                    name="fast_path", as_type="chain",
                    input={"route": fast.route,
                           "hits": len(fast.cases) + len(fast.chunks)},
                ) as span:
                    if on_delta is not None and hasattr(self.qa, "synthesize_stream"):
                        response = self._synthesize_streaming(fast, on_delta)
                    else:
                        response = self.qa.synthesize(fast)
                    update_observation(span, output={
                        "llm_used": response.get("llm_used"),
                    })
                return self._finalize(response, slots, tracker, [], "completed")
        # 快速路径证据不足或失败：优先 Deep Agents 生产 harness（plan + 委派），
        # 未配置或失败时降级回确定性 Agent 循环（串行升级）。
        if self.deep_agent is not None:
            return self._run_deep_agent(
                question, filters, top_k, slots, fast, tracker,
                on_event=on_event, on_delta=on_delta,
                cancel_event=cancel_event,
            )
        return self._run_agent_loop(
            question, filters, top_k, slots, fast, tracker,
            on_event=on_event, on_delta=on_delta,
        )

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

    def _chat_available(self) -> bool:
        """安全判断聊天客户端是否可用（联网搜索依赖）。"""
        try:
            return bool(self.chat and self.chat.is_available())
        except Exception:
            return False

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

    def stream_answer(
        self,
        question: str,
        filters: Any | None = None,
        top_k: int = 10,
        request_id: str = "",
        session_id: str | None = None,
        user_id: str = "anonymous",
        idempotency_key: str | None = None,
        regenerate_from_message_id: int | None = None,
        regeneration_instruction: str = "",
        cancel_event: Any | None = None,
    ) -> Any:
        """以 SSE 事件流输出 Supervisor 调度结果（含实时 agent 执行事件）。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters，显式覆盖文本推断。
            top_k: 检索候选数。
            request_id: HTTP 请求贯穿 ID，透传给 answer 供 Langfuse trace 关联。
            idempotency_key: 可选幂等键，重复请求直接返回首次结果。
            regenerate_from_message_id: 可选；重新生成目标助手消息编号。
            regeneration_instruction: 可选；重新生成附加指令。
            cancel_event: 可选取消事件，客户端断开后停止后续步骤。
        返回：
            事件迭代器：agent_event（实时执行步骤）→ retrieval（证据摘要）
            → delta（回答增量）→ done（完成）。
            载荷使用紧凑展示格式：空数组/空字段不输出，done 不重复证据。
        """
        # 第二层：answer 在后台线程同步执行，执行期产生的 agent_event 经队列
        # 实时转为 SSE 事件，避免"全部跑完再一次性输出"导致等待期无内容。
        # B1：请求即刻回执——SSE 首帧立即发 start（含 request_id），
        # 前端立刻进入“正在理解”状态，消除“请求发出后无响应”的空白。
        yield {"type": "start", "request_id": request_id}
        events_q: queue.Queue = queue.Queue()
        # 标记本次是否已通过真流式推送过回答增量：已流式时收尾不再切句重发。
        streamed = {"flag": False}
        streamed_parts: list[str] = []

        def on_event(record: dict[str, Any]) -> None:
            events_q.put(("event", record))

        def on_delta(text: str) -> None:
            # 第三层：普通/agent-loop 路径合成阶段边生成边推 delta。
            streamed["flag"] = True
            streamed_parts.append(text)
            events_q.put(("delta", text))

        def run() -> None:
            try:
                optional_kwargs: dict[str, Any] = {}
                if idempotency_key is not None:
                    optional_kwargs["idempotency_key"] = idempotency_key
                if cancel_event is not None:
                    optional_kwargs["cancel_event"] = cancel_event
                if regenerate_from_message_id is not None:
                    optional_kwargs["regenerate_from_message_id"] = int(
                        regenerate_from_message_id
                    )
                    optional_kwargs["regeneration_instruction"] = (
                        regeneration_instruction or ""
                    )
                response = self.answer(
                    question, filters=filters, top_k=top_k,
                    request_id=request_id, on_event=on_event, on_delta=on_delta,
                    session_id=session_id, user_id=user_id,
                    **optional_kwargs,
                )
                events_q.put(("result", response))
            except BaseException as exc:  # noqa: BLE001 - 透传异常让 SSE 展示失败
                events_q.put(("error", exc))

        # threading.Thread 默认不传播 contextvars：捕获创建线程时的请求上下文
        # （request_id / 模型灰度 / 观测上下文）让 worker 线程继承，否则 SSE
        # 主路径的 A/B 分桶与模型灰度在后台线程全部失效。
        _stream_ctx = contextvars.copy_context()
        threading.Thread(
            target=lambda: _stream_ctx.run(run),
            daemon=True,
            name="supervisor-stream-worker",
        ).start()
        while True:
            try:
                kind, payload = events_q.get(timeout=0.3)
            except queue.Empty:
                if cancel_event is not None and cancel_event.is_set():
                    response = {
                        "question": question,
                        "answer": "".join(streamed_parts).strip(),
                        "route": "cancelled",
                        "llm_used": bool(streamed_parts),
                        "llm_status": "cancelled_by_client",
                        "filters": {},
                        "reference_cases": [],
                        "cases": [],
                        "chunks": [],
                        "images": [],
                        "citations": [],
                        "warnings": ["客户端已断开，本次回答仅保留已生成的部分内容。"],
                        "counts": None,
                        "delegation_replies": [],
                        "matched_cases": [],
                        "forecast_summary": {},
                        "forecast_tips": [],
                        "session_id": session_id or "",
                        "termination_reason": "cancelled_by_client",
                        "partial": True,
                        "slots": {"route": "cancelled"},
                        "agent_runs": [],
                        "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
                    }
                    break
                continue
            if kind == "event":
                # 嵌套 event 字段：record 自带的 type（plan/delegate/tool）不与
                # SSE 事件类型 agent_event 冲突，前端从 data.event 取执行记录。
                yield {"type": "agent_event", "event": payload}
            elif kind == "delta":
                # 真流式回答增量（模型边生成边推送）。
                yield {"type": "delta", "text": payload}
            elif kind == "result":
                response = payload
                break
            else:
                if streamed_parts:
                    yield {"type": "answer_reset"}
                raise payload
        yield {"type": "retrieval", **_compact_stream_payload(response)}
        answer = response.get("answer") or ""
        # 图级流式可能先生成草稿、随后因降级而替换最终回答；对账不一致时
        # 先清空页面草稿，再重放权威 answer，避免残留错误半截内容。
        draft = "".join(streamed_parts).strip()
        if streamed["flag"] and draft != answer.strip():
            yield {"type": "answer_reset"}
            for part in _split_answer_sentences(answer):
                if part.strip():
                    yield {"type": "delta", "text": part}
        elif not streamed["flag"]:
            # 未走真流式（非 Deep 或模型不可用）时保持切句回放。
            for part in _split_answer_sentences(answer):
                if part.strip():
                    yield {"type": "delta", "text": part}
        yield {"type": "done", **_compact_done_payload(response)}

    def _finalize(
        self,
        response: dict[str, Any],
        slots: dict[str, Any],
        tracker: BudgetTracker,
        runs: list[dict[str, Any]],
        termination_reason: str,
    ) -> dict[str, Any]:
        """在标准响应上追加 agent 审计字段。"""
        response["slots"] = slots
        response["agent_runs"] = runs
        response["termination_reason"] = termination_reason
        response["budget"] = tracker.to_dict()
        # P3：知识库检索为空且配置允许 → 升级联网搜索补充回答
        # （不替换领域结论，仅在原回答后追加联网段落）。
        if (
            self.settings.rag_empty_upgrade_web_search
            and self.settings.web_search_enabled
            and response.get("llm_status") == "no_evidence"
            and slots.get("route") != "general_chat"
        ):
            self._upgrade_empty_to_web_search(response, slots)
        return response

def _compact_stream_payload(response: dict[str, Any]) -> dict[str, Any]:
    """生成 SSE retrieval 展示载荷：裁剪空数组、空字段与 chunk 原文。

    参数说明：
        response: answer() 的完整响应字典。
    返回：
        仅含前端展示所需字段的字典；cases 的指标空字段与空数组被裁剪，
        chunks 不携带全文，避免把服务端完整响应原样透传。
    """
    payload: dict[str, Any] = {
        "question": response.get("question"),
        "session_id": response.get("session_id"),
        "route": response.get("route"),
        "llm_used": response.get("llm_used"),
        "llm_status": response.get("llm_status"),
        "filters": response.get("filters"),
        "slots": response.get("slots"),
        "citations": response.get("citations") or [],
        "web_search": response.get("web_search"),
        "termination_reason": response.get("termination_reason"),
        "partial": bool(response.get("partial")),
        "budget": response.get("budget"),
        # P3：本轮消息编号（done 前可先落地，前端尽早启用消息操作）。
        "message_id": response.get("assistant_message_id"),
        "version_group_id": response.get("version_group_id") or "",
        "version": int(response.get("version") or 1),
        "regenerated_from_message_id": response.get("regenerated_from_message_id"),
        "regeneration_instruction": response.get("regeneration_instruction") or "",
        "source_user_message_id": response.get("source_user_message_id"),
    }
    for key in ("reference_cases", "warnings", "agent_runs"):
        value = response.get(key)
        if value:
            payload[key] = value
    # 子 Agent 委派回复透传，供前端直接渲染 markdown（可观测性诉求）。
    delegation_replies = response.get("delegation_replies")
    if delegation_replies:
        payload["delegation_replies"] = delegation_replies
    # 相似个例匹配结果透传（top3 + 预报提示），供前端展示。
    matched_cases = response.get("matched_cases")
    if matched_cases:
        payload["matched_cases"] = matched_cases
    forecast_summary = response.get("forecast_summary")
    if forecast_summary:
        payload["forecast_summary"] = forecast_summary
    forecast_tips = response.get("forecast_tips")
    if forecast_tips:
        payload["forecast_tips"] = forecast_tips
    cases = response.get("cases")
    if cases:
        payload["cases"] = [_compact_case(item) for item in cases]
    images = response.get("images")
    if images:
        payload["images"] = [_compact_image(item) for item in images]
    chunks = response.get("chunks")
    if chunks:
        payload["chunks"] = [_compact_chunk(item) for item in chunks]
    return payload


def _compact_done_payload(response: dict[str, Any]) -> dict[str, Any]:
    """生成 SSE done 收尾载荷：只带状态与最终引用，不重复 cases/images/chunks。

    参数说明：
        response: answer() 的完整响应字典。
    返回：
        收尾事件所需的最小字段集合。
    """
    payload: dict[str, Any] = {
        "question": response.get("question"),
        "session_id": response.get("session_id"),
        "route": response.get("route"),
        "llm_used": response.get("llm_used"),
        "llm_status": response.get("llm_status"),
        "slots": response.get("slots"),
        "citations": response.get("citations") or [],
        "web_search": response.get("web_search"),
        "termination_reason": response.get("termination_reason"),
        "partial": bool(response.get("partial")),
        "budget": response.get("budget"),
        # P3：本轮助手消息编号与版本组信息，供前端启用消息操作与版本切换。
        "message_id": response.get("assistant_message_id"),
        "user_message_id": response.get("user_message_id"),
        "version_group_id": response.get("version_group_id") or "",
        "version": int(response.get("version") or 1),
        "regenerated_from_message_id": response.get("regenerated_from_message_id"),
        "regeneration_instruction": response.get("regeneration_instruction") or "",
        "source_user_message_id": response.get("source_user_message_id"),
    }
    for key in ("warnings", "agent_runs", "matched_cases", "forecast_tips"):
        value = response.get(key)
        if value:
            payload[key] = value
    forecast_summary = response.get("forecast_summary")
    if forecast_summary:
        payload["forecast_summary"] = forecast_summary
    return payload


def _case_ref_dict(item: Any) -> dict[str, Any] | None:
    """把个例（dict 或带属性的对象）转成记忆引用最小字段；无效返回 None。

    参数说明：
        item: 响应中的 cases/matched_cases 元素。
    返回：
        含 case_id/title/date_range/disaster_types/… 的引用字典。
    """
    if isinstance(item, dict):
        case_id = str(item.get("case_id") or item.get("id") or "").strip()
        if not case_id:
            return None
        return {
            "case_id": case_id,
            "title": str(item.get("title") or item.get("case_title") or ""),
            "date_range": str(item.get("date_range") or ""),
            "disaster_types": [str(v) for v in (item.get("disaster_types") or [])],
            "affected_areas": [str(v) for v in (item.get("affected_areas") or [])],
            "source_pdf": str(item.get("source_pdf") or ""),
        }
    case_id = str(getattr(item, "case_id", "") or "").strip()
    if not case_id:
        return None
    return {
        "case_id": case_id,
        "title": str(getattr(item, "title", "") or getattr(item, "case_title", "") or ""),
        "date_range": str(getattr(item, "date_range", "") or ""),
        "disaster_types": [str(v) for v in (getattr(item, "disaster_types", None) or [])],
        "affected_areas": [str(v) for v in (getattr(item, "affected_areas", None) or [])],
        "source_pdf": str(getattr(item, "source_pdf", "") or ""),
    }


def _compact_case(case: dict[str, Any]) -> dict[str, Any]:
    """裁剪个例字典：score 为空不输出，指标/预警空字段不输出。

    参数说明：
        case: CaseEvidence.to_dict() 生成的个例字典。
    返回：
        去掉空值后的紧凑个例字典。
    """
    compact: dict[str, Any] = {}
    for key, value in case.items():
        if key == "score" and value is None:
            continue
        if key == "metrics" and isinstance(value, list):
            compact[key] = [_compact_metric(item) for item in value]
        elif key == "warnings" and isinstance(value, list):
            if value:
                compact[key] = value
        elif value is not None:
            compact[key] = value
    return compact


def _compact_metric(metric: dict[str, Any]) -> dict[str, Any]:
    """裁剪指标字典：值为空（None/空串）的辅助字段不输出。

    参数说明：
        metric: MetricEvidence.to_dict() 生成的指标字典。
    返回：
        只保留非空字段的指标字典。
    """
    return {
        key: value
        for key, value in metric.items()
        if value is not None and value != ""
    }


def _compact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """裁剪文本证据：SSE 展示不携带全文，仅保留定位信息。

    参数说明：
        chunk: ChunkEvidence.to_dict() 生成的文本证据字典。
    返回：
        去掉 text 全文后的紧凑字典（title/score/seq 等定位字段保留）。
    """
    return {
        key: value
        for key, value in chunk.items()
        if key != "text" and value is not None
    }


def _compact_image(image: dict[str, Any]) -> dict[str, Any]:
    """裁剪图件字典：空字段不输出（url 等关键字段保留）。

    参数说明：
        image: ImageEvidence.to_dict() 生成的图件字典。
    返回：
        去掉空值后的紧凑图件字典。
    """
    return {
        key: value
        for key, value in image.items()
        if value is not None and value != ""
    }


def _split_answer_sentences(text: str) -> list[str]:
    """把回答文本按中文句读切分为流式增量。

    参数说明：
        text: 模型回答全文。
    返回：
        按句号/问号/感叹号/换行切分的片段列表（分隔符保留在前段）。
    """
    if not text:
        return []
    tokens = re.split(r"([。！？\n])", text)
    parts: list[str] = []
    buffer = ""
    for token in tokens:
        buffer += token
        if token in "。！？\n" and buffer.strip():
            parts.append(buffer)
            buffer = ""
    if buffer.strip():
        parts.append(buffer)
    return parts

def _counts_from_dict(data: dict[str, Any]) -> CountEvidence:
    """把 PG 子 Agent 返回的 counts 字典转换为冻结证据模型。

    参数说明：
        data: {"total", "case_ids", "groups": [{"key","count","dimension"}]}。
    返回：
        CountEvidence；total 非法时按 0 处理。
    """
    groups = [
        CountGroup(
            key=str(item.get("key") or ""),
            count=int(item.get("count") or 0),
            dimension=str(item.get("dimension") or ""),
        )
        for item in (data.get("groups") or [])
    ]
    return CountEvidence(
        total=int(data.get("total") or 0),
        case_ids=[str(item) for item in (data.get("case_ids") or []) if item],
        groups=groups,
    )


# --------------------------------------------------------------------------
# Deep Agents 生产路径辅助函数
# --------------------------------------------------------------------------

_DEEP_AGENT_TERMS = (
    "实况", "详情", "具体", "怎么个", "为什么", "原因", "对比", "比较",
    "差异", "分析", "总结", "不同", "差别", "区别", "不同点",
)


def _needs_deep_agent(slots: dict[str, Any], question: str) -> bool:
    """判断问题是否需要 Deep Agent 深度编排（plan + 子 Agent 委派）。

    参数说明：
        slots: 意图槽位。
        question: 用户原始问题。
    返回：
        含地点问句或需要多步推理/详情时返回 True；纯结构化计数返回 False。
    """
    # 相似个例匹配类问题必须走 Deep 编排，由主 Agent 委派 smart_case_match_agent。
    if slots.get("route") == "similar_cases":
        return True
    if slots.get("location_question"):
        return True
    # 比较/多目标问题必须拆多个子任务（1月计数、7月计数、比较），强制深度编排。
    if slots.get("multi_target"):
        return True
    # 跨轮指代（用户指代上一轮已定位个例）必须走 Deep 编排，
    # 确保 _compose_deep_task 注入记忆白名单并形成硬约束。
    if slots.get("cross_turn_ref"):
        return True
    return any(term in question for term in _DEEP_AGENT_TERMS)


def _compose_comparison_hint(slots: dict[str, Any]) -> str:
    """生成比较/多目标任务的第二目标提示文本。

    参数说明：
        slots: 意图槽位（含 multi_target 与 comparison_* 字段）。
    返回：
        提示文本；非多目标问题返回空串。
    """
    if not slots.get("multi_target"):
        return ""
    start = slots.get("comparison_start_date")
    end = slots.get("comparison_end_date")
    start_md = slots.get("comparison_start_month_day")
    end_md = slots.get("comparison_end_month_day")
    if start and end:
        window = f"{start} ~ {end}"
    elif start_md and end_md:
        window = (
            f"{start_md // 100}月{start_md % 100}日 ~ "
            f"{end_md // 100}月{end_md % 100}日"
        )
    else:
        window = "未明确（请结合问题自行拆解目标时间窗）"
    return (
        "这是一个多目标比较问题，必须拆成多个子任务分别统计/检索后再对比。"
        f"另一个目标时间窗：{window}。"
        "请先用 write_todos 规划子任务（如 1月计数、7月计数、比较），"
        "再按需委派 pg_agent/milvus_agent。"
    )


def _compose_similar_case_hint(slots: dict[str, Any]) -> str:
    """相似个例类任务：明确要求主 Agent 委派 smart_case_match_agent。

    参数说明：
        slots: 意图槽位（含 route）。
    返回：
        委派提示文本；非相似个例路由返回空串。
    """
    if slots.get("route") != "similar_cases":
        return ""
    memory_refs = slots.get("memory_case_refs") or []
    memory_kb_hit = [
        ref for ref in memory_refs
        if (ref.get("reference_type") or "") == "knowledge_case"
    ]
    # P3（2026-11-23 修复）：若上一轮已定位库内个例（knowledge_case 白名单）
    # 或存在跨轮指代，说明描述的是库内已有过程，禁止委派 smart_case_match_agent，
    # 避免与 _SUBAGENT_TRIGGER_GUIDE 的“命中库内就不调用”约束互相冲突。
    if memory_kb_hit or slots.get("cross_turn_ref"):
        return (
            "用户指代的是上一轮已定位的库内个例：直接做库内分析，"
            "禁止委派 smart_case_match_agent，禁止按日期窗/灾种重新全库检索。"
        )
    return (
        "这是一个相似个例匹配任务：请用 write_todos 规划后，"
        "委派 smart_case_match_agent 去历史个例库匹配相似过程并做参考分析，"
        "不要用 pg_find_cases 自行罗列个例。"
    )


_SUBAGENT_TRIGGER_GUIDE = (
    "【子 Agent 触发场景】\n"
    "- smart_case_match_agent：仅当知识库预检未命中、且上一轮记忆也未定位库内个例——"
    "用户描述的是【不在库中的当前/新发生灾害过程】（实况/环流/强度描述，问题无具体库内日期锚点）"
    "并要求分析、预警、预报、预判或历史参考时，才委派 smart_case_match_agent "
    "去历史个例库匹配 top3 相似个例做参考研判；若预检已命中库内个例，或上一轮记忆"
    "已定位库内个例（如“分析一下7月28日强对流天气过程”这类库内已有过程，或“帮我分析一下"
    "1月3号这个灾害”指代上一轮列出的库内过程），直接做库内分析，"
    "不要调用 smart_case_match_agent，也不要用 milvus_search_chunks / pg_find_cases "
    "自行罗列替代。\n"
    "- pg_agent / milvus_agent / object_agent：结构化检索、原文检索、图件装配。"
)


def _compose_deep_task(question: str, state: AgentState) -> str:
    """组装 Deep Agents 委派任务：问题 + 确定性预检摘要 + 个例白名单。

    参数说明：
        question: 用户原始问题。
        state: 预检后的证据包（counts/cases 已由 PG 确定性填充）。
    返回：
        交给主 Agent 的完整任务文本。
    """
    lines = [f"用户问题：{question}", ""]
    hint = _compose_comparison_hint(state.slots)
    if hint:
        lines.append(hint)
        lines.append("")
    similar_hint = _compose_similar_case_hint(state.slots)
    if similar_hint:
        lines.append(similar_hint)
        lines.append("")
    if state.counts:
        lines.append(f"确定性预检：共命中 {state.counts.total} 个灾害个例。")
        if state.counts.groups:
            group_text = "；".join(
                f"{item.key} {item.count}次" for item in state.counts.groups[:10]
            )
            lines.append(f"分组统计：{group_text}")
    # 跨轮指代：用户指代上一轮已定位个例，以记忆白名单为唯一事实来源，
    # 不再输出 prepass 宽泛的「已定位个例」列表，避免两个白名单冲突（如 2.19 被误带入）。
    cross_turn = bool(state.slots.get("cross_turn_ref"))
    memory_refs = state.slots.get("memory_case_refs") or []
    if cross_turn and memory_refs:
        lines.append("【上一轮指代个例（强制白名单）】")
        for ref in memory_refs[:40]:
            title = ref.get("title") or ref.get("case_id") or ""
            lines.append(f"- {title}")
        whitelist_ids = ",".join(
            ref.get("case_id") or "" for ref in memory_refs[:40]
        )
        lines.append(f"强制白名单 case_ids：{whitelist_ids}")
        lines.append(
            "用户指代的是上一轮已定位的个例。只允许分析白名单内个例；"
            "禁止按日期窗/灾种重新全库检索，禁止扩大到白名单之外；"
            "委派 milvus_agent/object_agent 时 case_ids 必须等于该白名单。"
        )
    else:
        if state.cases:
            lines.append("已定位个例：")
            for case in state.cases[:MAX_CASES_IN_CONTEXT]:
                date_range = (
                    f"（{case.start_date}~{case.end_date or ''}）"
                    if case.start_date else ""
                )
                lines.append(f"- {case.title}{date_range}")
            hidden = len(state.cases) - min(len(state.cases), MAX_CASES_IN_CONTEXT)
            if hidden > 0:
                lines.append(
                    f"（另有 {hidden} 个未列出，共 {len(state.cases)} 个；"
                    "需要时按下方白名单 case_ids 取详情）"
                )
        case_ids = [case.case_id for case in state.cases[:50]]
        if not case_ids and state.counts:
            case_ids = list(state.counts.case_ids[:50])
        if case_ids:
            lines.append(f"个例白名单 case_ids：{','.join(case_ids)}")
            lines.append("需要原文站点级细节时，请把上述 case_ids 白名单传给 milvus_search_chunks。")
    # P3：注入会话短期记忆（上一轮问答 + 可用个例），支持「这8次」类跨轮指代。
    memory_packet = state.slots.get("memory_packet") or {}
    previous_turn = memory_packet.get("previous_turn") or {}
    available_refs = memory_packet.get("available_case_refs") or []
    if previous_turn or available_refs:
        lines.append("")
        lines.append("【历史上下文（上一轮会话记忆）】")
        if previous_turn.get("question"):
            lines.append(f"上一轮问题：{previous_turn.get('question')}")
        if previous_turn.get("answer_summary"):
            lines.append(f"上一轮结论：{previous_turn.get('answer_summary')}")
        if available_refs:
            lines.append("上一轮已定位个例：")
            for ref in available_refs[:20]:
                title = ref.get("title") or ref.get("case_id") or ""
                date_range = ref.get("date_range") or ""
                lines.append(f"- {title}{'（' + date_range + '）' if date_range else ''}")
            case_ids = ",".join(ref.get("case_id") or "" for ref in available_refs[:40])
            lines.append(f"个例白名单 case_ids：{case_ids}")
            lines.append(
                "若用户指代这些个例（如「这8次/上述个例」），"
                "请直接复用上述 case_ids 取详情，不要重新全库检索。"
            )
        lines.append("")
    # P4：注入长期记忆画像（用户偏好/关注区域/分析习惯）。
    profile_text = str((memory_packet.get("profile_text") or "")).strip()
    if profile_text:
        lines.append("")
        lines.append("【用户画像与长期偏好】")
        lines.append(profile_text)
        lines.append("")
    # P5：注入会话级临时反馈要求（低权限，仅影响回答质量，不改变检索范围）。
    guidance_text = str((memory_packet.get("guidance_text") or "")).strip()
    if guidance_text:
        lines.append("")
        lines.append("【会话反馈要求】")
        lines.append(guidance_text)
        lines.append("")
    # P3：重新生成的附加指令单独成段（低权限，仅影响本次回答质量）。
    regeneration_instruction = str(
        (memory_packet.get("regeneration_instruction") or "")).strip()
    if regeneration_instruction:
        lines.append("")
        lines.append("【本次重新生成要求】")
        lines.append(regeneration_instruction)
        lines.append("")
    # M1：无论 route 是否 similar_cases，都注入子 Agent 触发场景说明，
    # 把"是否需要相似个例参考"的判断权交给主 Agent（不依赖硬编码关键词）。
    lines.append("")
    lines.append(_SUBAGENT_TRIGGER_GUIDE)
    lines.append("")
    lines.append("请继续完成回答：先判断用户意图属于哪类，再用 write_todos 规划并委派，最终给出完整结论。")
    return "\n".join(lines)


# 委派回复文本上限：超长按段落中间截断（保留头尾）。
# 说明：早期实现只保留开头，会把长回复尾部（如 7 月第 6 次过程的 46.8℃）丢掉，
#      导致模型引用该数值时证据校验失败；改为保留头尾后，两端关键数值均保留。
_DELEGATE_REPLY_MAX_CHARS = 6000


def _delegate_reply_title(agent: str, task: str) -> str:
    """构造委派回复证据块标题，尽量带上目标月份便于区分。"""
    match = re.search(r"(20\d{2})?\s*年?(\d{1,2})月", task or "")
    if match:
        year = match.group(1) or ""
        month = match.group(2)
        if year:
            return f"子Agent回复：{agent}（{year}年{month}月）"
        return f"子Agent回复：{agent}（{month}月）"
    return f"子Agent回复：{agent}"


def _clip_delegate_reply(reply: str, max_chars: int = _DELEGATE_REPLY_MAX_CHARS) -> str:
    """超长委派回复中间截断，保留开头统计与尾部极端数值；普通长度原样保留。"""
    if len(reply) <= max_chars:
        return reply
    head_budget = max_chars * 2 // 3
    tail_budget = max_chars - head_budget
    head = reply[:head_budget]
    tail = reply[-tail_budget:]
    # 尽量在段落边界截断，避免切断句子。
    head_cut = head.rfind("\n\n")
    if head_cut > 0:
        head = head[:head_cut]
    tail_cut = tail.find("\n\n")
    if tail_cut != -1:
        tail = tail[tail_cut + 2:]
    return head.rstrip() + "\n……（委派回复中间部分已截断）……\n" + tail.lstrip()


def _extract_deep_evidence(
    graph_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """从 Deep Agents 图输出消息提取计划、委派记录、委派回复与结构化证据。

    参数说明：
        graph_result: graph.invoke() 返回的 {"messages": [...]}。
    返回：
        (plan_steps, delegation_runs, evidence)：
        plan_steps: write_todos 计划调用记录；
        delegation_runs: task 子 Agent 委派记录；
        evidence: {"cases"/"chunks"/"images"/"counts"/"delegation_replies"} 结构化证据。
    """
    plan_steps: list[dict[str, Any]] = []
    delegation_runs: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {
        "cases": [], "chunks": [], "images": [], "counts": None,
        "delegation_replies": [],
        "matched_cases": [], "forecast_summary": {}, "forecast_tips": [],
    }
    # task 工具调用 id -> {"agent", "task"}，用于把 ToolMessage 关联到委派调用。
    task_calls: dict[str, dict[str, Any]] = {}
    delegate_seq = 0
    for message in graph_result.get("messages") or []:
        for tool_call in (getattr(message, "tool_calls", None) or []):
            name = str(tool_call.get("name") or "")
            args = tool_call.get("args") or {}
            if name == "write_todos":
                plan_steps.append({
                    "type": "plan", "tool": "write_todos", "todos": args,
                })
            elif name in (
                "pg_find_cases", "pg_count_cases", "milvus_search_chunks",
                "object_lookup_images", "smart_case_match_search",
            ):
                # M6：记录主 Agent 直接工具调用（供前端"Agent 执行流程"面板展示）。
                delegation_runs.append({
                    "type": "tool", "tool": name,
                    "args": _summarize_run_args(dict(args)),
                    "agent": "supervisor",
                })
            elif name == "task":
                agent = str(args.get("subagent_type") or args.get("agent") or "")
                task = str(args.get("description") or args.get("task") or "")
                delegation_runs.append({
                    "type": "delegate", "tool": "task",
                    "agent": agent,
                    "task": task,
                })
                call_id = tool_call.get("id")
                if call_id:
                    task_calls[str(call_id)] = {"agent": agent, "task": task}
        # 委派回复识别：deepagents 的 TaskMessage 内容是子 Agent 最后一条文本回复，
        # 而非内部工具 JSON；把它并入证据集（方案 A），让校验与合成可见委派产出。
        task_info = None
        call_id = getattr(message, "tool_call_id", None)
        if call_id:
            task_info = task_calls.get(str(call_id))
        if isinstance(message, ToolMessage) and task_info:
            reply = str(getattr(message, "content", "") or "").strip()
            task = task_info["task"]
            # 结构化回复（response_format）时，ToolMessage 内容是 JSON；
            # 用其中的 report 字段作为可读回复展示，结构化字段走下方证据提取。
            payload = _parse_tool_json(reply)
            display_reply = reply
            if isinstance(payload, dict) and payload.get("report"):
                display_reply = str(payload["report"])
            # 防回声：回复文本 == 委派任务文本视为未回复，不回流证据。
            if reply and reply != task.strip():
                evidence["delegation_replies"].append({
                    "agent": task_info["agent"],
                    "task": task,
                    "reply": display_reply,
                })
                # 纯文本回复并入 chunks（chunk_type=delegate_reply）；
                # JSON 证据仍走既有结构化路径，避免重复计一次。
                if _parse_tool_json(reply) is None:
                    delegate_seq += 1
                    evidence["chunks"].append({
                        "chunk_id": f"delegate:{task_info['agent']}:{delegate_seq}",
                        "case_id": "",
                        "case_code": "",
                        "chunk_type": "delegate_reply",
                        "title": _delegate_reply_title(task_info["agent"], task),
                        "text": _clip_delegate_reply(reply),
                        "score": 1.0,
                        "seq": 0,
                    })
        payload = _parse_tool_json(getattr(message, "content", ""))
        if not payload:
            continue
        if payload.get("cases"):
            evidence["cases"].extend(payload["cases"])
        if payload.get("chunks"):
            evidence["chunks"].extend(payload["chunks"])
        if payload.get("images"):
            evidence["images"].extend(payload["images"])
        if payload.get("matched_cases"):
            evidence["matched_cases"].extend(payload["matched_cases"])
        if payload.get("forecast_summary"):
            evidence["forecast_summary"] = payload["forecast_summary"]
        if payload.get("forecast_tips"):
            evidence["forecast_tips"].extend(payload["forecast_tips"])
        if "total" in payload or "groups" in payload:
            evidence["counts"] = payload
    return plan_steps, delegation_runs, evidence


def _summarize_run_args(args: dict[str, Any]) -> dict[str, Any]:
    """工具调用参数摘要：长浮点向量只保留长度，其余 JSON 安全化。

    参数说明：
        args: 工具调用参数 dict。
    返回：
        可 JSON 序列化的参数摘要。
    """
    summary: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, list):
            if value and all(isinstance(item, (int, float)) for item in value) and len(value) > 8:
                summary[key] = f"list[{len(value)}]"
            else:
                summary[key] = list(value)
        elif isinstance(value, dict):
            summary[key] = _summarize_run_args(value)
        elif value is not None:
            summary[key] = value
    return summary


def _parse_tool_json(content: Any) -> dict[str, Any] | None:
    """把工具结果消息内容解析为 JSON 字典；非 JSON 内容返回 None。

    参数说明：
        content: langchain 消息内容（工具结果通常为 JSON 字符串）。
    返回：
        解析后的字典；无法解析或不是字典时返回 None。
    """
    if not isinstance(content, str) or not content.strip():
        return None
    text = content.lstrip()
    if not (text.startswith("{") or text.startswith("[")):
        return None
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _final_answer_is_unfinished(answer: str) -> bool:
    """判断主 Agent 最终回答是否处于"未完成语态"（以计划/思考措辞开头）。

    参数说明：
        answer: 主 Agent 最终回答文本。
    返回：
        True 表示回答以"我需要/首先/接下来/我的计划是"等未完成措辞开头，
        说明模型把推理草稿当成了最终答案，应回退证据约束合成。
    """
    text = answer.strip()
    return bool(
        re.match(
            r"^(我需要|首先|接下来|我的计划是|先让我|让我先|我在想)",
            text,
        )
    )


def _final_answer_too_weak(answer: str, result: Any) -> bool:
    """判断主 Agent 最后一条回答是否"过弱"（短且无任何证据引用/数值）。

    参数说明：
        answer: 主 Agent 最终回答文本。
        result: 已装配证据的检索结果。
    返回：
        True 表示回答过短且未引用证据，应回退证据约束合成。
    """
    text = answer.strip()
    if len(text) >= 80:
        return False
    return not _answer_has_evidence_refs(text, result)


def _answer_has_evidence_refs(text: str, result: Any) -> bool:
    """检查回答是否引用了证据（数值 / 个例标题或编号）。

    参数说明：
        text: 主 Agent 最终回答文本。
        result: 已装配证据的检索结果。
    返回：
        True 表示回答包含至少一种证据引用。
    """
    # 去编号输出：不再依赖 [Px] 引用标记（模型被禁止输出编号），
    # 数值（含日期）与个例标题/编号任一命中即视为有依据。
    if re.search(r"\d", text):
        return True
    for case in result.cases:
        if case.title and case.title in text:
            return True
        if case.case_code and case.case_code in text:
            return True
    return False


def _extract_final_answer(messages: list[Any]) -> str:
    """从图输出消息中取最后一条无工具调用的模型回答。

    参数说明：
        messages: graph.invoke() 返回的消息列表。
    返回：
        Deep Agent 的最终回答文本；未找到时返回空串。
    """
    for message in reversed(messages):
        if (
            isinstance(message, AIMessage)
            and message.content
            and not getattr(message, "tool_calls", None)
        ):
            return str(message.content)
    return ""


def _extract_general_sources(messages: list[Any]) -> list[dict[str, Any]]:
    """从开放域工具消息中提取去重后的来源。

    参数说明：
        messages: 开放域 Agent 图返回的消息列表。
    返回：
        title/url/observed_at 来源字典列表，按首次出现顺序去重。
    """
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if str(getattr(message, "name", "") or "") != "web_search":
            continue
        try:
            payload = json.loads(str(message.content or "{}"))
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for source in payload.get("sources") or []:
            if not isinstance(source, dict):
                continue
            url = str(source.get("url") or "")
            key = url or str(source.get("title") or "")
            if not key or key in seen:
                continue
            seen.add(key)
            result.append(source)
    return result

