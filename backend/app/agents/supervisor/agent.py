"""主 Agent（Supervisor）ReAct 调度：快速路径 + 串行升级 + 早停 + 降级。

调度顺序固定 PG → Milvus → Object；任一环节证据充分即早停，
预算超限或异常时降级回确定性单轮管线（服务不挂）。
"""

from __future__ import annotations

import contextvars
import logging
import queue
import threading
import uuid
from typing import Any

from app.agents.supervisor.agent_loop import AgentLoopMixin
from app.agents.supervisor.budget import AgentBudget, BudgetTermination, BudgetTracker
from app.agents.supervisor.compact import (
    _case_ref_dict,
    _compact_case,
    _compact_chunk,
    _compact_done_payload,
    _compact_image,
    _compact_metric,
    _compact_stream_payload,
    _counts_from_dict,
    _split_answer_sentences,
)
from app.agents.supervisor.deep_path import DeepPathMixin
from app.agents.supervisor.dispatch import slots_from_intent
from app.agents.supervisor.events import (
    AgentEventCallbackHandler,
    _callback_agent_label,
    _emit_llm_event,
    _parse_callback_inputs,
)
from app.agents.supervisor.evidence import judge_evidence_sufficient
from app.agents.supervisor.extraction import (
    _DELEGATE_REPLY_MAX_CHARS,
    _answer_has_evidence_refs,
    _clip_delegate_reply,
    _delegate_reply_title,
    _extract_deep_evidence,
    _extract_final_answer,
    _extract_general_sources,
    _final_answer_is_unfinished,
    _final_answer_too_weak,
    _parse_tool_json,
    _summarize_run_args,
)
from app.agents.supervisor.general import GeneralAnswerMixin
from app.agents.supervisor.prompts import (
    _DEEP_AGENT_TERMS,
    _SUBAGENT_TRIGGER_GUIDE,
    _compose_comparison_hint,
    _compose_deep_task,
    _compose_similar_case_hint,
    _needs_deep_agent,
)
from app.agents.supervisor.turn_flow import TurnFlowMixin
from app.core.langfuse import (
    attach_request_config,
    child_trace_scope,
    root_trace_scope,
    set_request_id,
    set_trace_tags,
    update_observation,
)
from app.observability.metrics import record_route
from app.observability.context import context_scope
from app.services.feedback.guidance import render_session_guidance
from app.services.query.intent import (
    has_explicit_similar_semantics,
    has_implicit_similar_signal,
    parse_query_intent,
)
from app.services.query.models import RetrievalResult
from app.services.query.qa import QuestionAnswerAgent
from app.services.query.relevance import classify_kb_relevance
from app.services.query.retrieval import QueryRetrievalService

# 兼容导出：拆分前这些符号均位于 agent.py，保留原导入路径供既有调用方使用。
__all__ = [
    "AgentEventCallbackHandler",
    "SupervisorAgent",
    "_DEEP_AGENT_TERMS",
    "_DELEGATE_REPLY_MAX_CHARS",
    "_SUBAGENT_TRIGGER_GUIDE",
    "_answer_has_evidence_refs",
    "_callback_agent_label",
    "_case_ref_dict",
    "_clip_delegate_reply",
    "_compact_case",
    "_compact_chunk",
    "_compact_done_payload",
    "_compact_image",
    "_compact_metric",
    "_compact_stream_payload",
    "_compose_comparison_hint",
    "_compose_deep_task",
    "_compose_similar_case_hint",
    "_counts_from_dict",
    "_delegate_reply_title",
    "_emit_llm_event",
    "_extract_deep_evidence",
    "_extract_final_answer",
    "_extract_general_sources",
    "_final_answer_is_unfinished",
    "_final_answer_too_weak",
    "_needs_deep_agent",
    "_parse_callback_inputs",
    "_parse_tool_json",
    "_split_answer_sentences",
    "_summarize_run_args",
]

LOGGER = logging.getLogger("uvicorn.error")


class SupervisorAgent(
    TurnFlowMixin,
    GeneralAnswerMixin,
    DeepPathMixin,
    AgentLoopMixin,
):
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
            # T09：把任务局部维度（agent_type/run_id/session_id/span_id）写入
            # 观测上下文，日志与指标可据此按 Agent/运行/会话归因。
            with context_scope(
                agent_type="supervisor",
                run_id=run_id,
                session_id=resolved_session_id or "",
                span_id=str(getattr(root, "id", "") or ""),
            ):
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
