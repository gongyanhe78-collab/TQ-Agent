"""运行期问答 HTTP 路由。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.api.dependencies import CurrentUserDep
from fastapi.responses import StreamingResponse

from app.api.schemas.query import QueryRequest
from app.observability.context import current_context, set_request_context
from app.observability.metrics import (
    record_answer_duration,
    record_request,
    record_sse_disconnect,
    record_sse_stream,
    record_ttft,
)
from app.services.cost.collector import (
    UsageCollector,
    bind_usage_collector,
    reset_usage_collector,
)
from app.security.circuit_breaker import CircuitBreaker
from app.security.content_safety import ContentBlockedError
from app.security.ratelimit import RateLimitExceeded
from app.services.query.cost_guard import CostQuotaExceeded

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("")
async def answer_query(payload: QueryRequest, request: Request, user: CurrentUserDep) -> dict[str, Any]:
    """执行一次非流式证据约束问答（Supervisor 主 Agent 调度）。

    说明：
        async + asyncio.to_thread：supervisor.answer 为同步阻塞调用（内部含
        requests 模型请求），放入工作线程执行避免阻塞事件循环；asyncio.to_thread
        会把当前上下文（middleware 设置的 request_id、Langfuse observation 上下文）
        拷贝到工作线程，保证埋点 request_id 贯穿与 span 父子关系可靠。

    参数说明：
        payload: 用户问题、候选数量与可选结构化过滤。
        request: FastAPI 请求，用于读取进程级服务容器。
    """
    container = request.app.state.container
    set_request_context(
        user_id=str(user["user_id"]),
        session_id=str(payload.session_id or ""),
    )
    # 阶段8：按灰度规则解析当前请求的对话模型，写入请求上下文（模型客户端读取）。
    config_service = getattr(container, "config_service", None)
    if config_service is not None:
        config_service.apply_request_models(
            str(user["user_id"]),
            role=str(user.get("role") or ""),
        )

    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
    # 阶段5：限流 + 成本配额预检 + 熔断（在 current_user 校验之后、调模型之前）。
    _apply_request_guards(container, str(user["user_id"]))
    # 阶段6：输入内容安全检查（命中敏感词直接拦截）。
    _check_input_safety(container, payload.question)
    # 熔断计数由聊天客户端层负责（真实模型调用成败的唯一事实源）；
    # Supervisor 会把模型失败降级吞掉，路由层不再管理熔断计数。
    collector = UsageCollector()
    token = bind_usage_collector(collector)
    try:
        result = await asyncio.to_thread(
            container.supervisor.answer,
            payload.question,
            filters=filters,
            top_k=payload.top_k,
            request_id=request_id,
            session_id=payload.session_id,
            user_id=str(user["user_id"]),
            idempotency_key=payload.idempotency_key,
            regenerate_from_message_id=payload.regenerate_from_message_id,
            regeneration_instruction=payload.regeneration_instruction,
        )
        _record_usage_estimate(
            container, str(user["user_id"]), payload.question, result, collector=collector
        )
        _sanitize_answer_output(container, result)
    finally:
        reset_usage_collector(token)
    await _flush_usage_events(collector, getattr(container, "usage_repository", None))
    return result


@router.post("/stream")
async def stream_query(
    payload: QueryRequest,
    request: Request,
    user: CurrentUserDep,
) -> StreamingResponse:
    """以 SSE 输出检索证据、回答增量与最终引用（Supervisor 主 Agent 调度）。

    参数说明：
        payload: 用户问题、候选数量与可选结构化过滤。
        request: FastAPI 请求，用于读取进程级服务容器。
    """
    container = request.app.state.container
    set_request_context(
        user_id=str(user["user_id"]),
        session_id=str(payload.session_id or ""),
    )
    # 阶段8：按灰度规则解析当前请求的对话模型，写入请求上下文（模型客户端读取）。
    config_service = getattr(container, "config_service", None)
    if config_service is not None:
        config_service.apply_request_models(
            str(user["user_id"]),
            role=str(user.get("role") or ""),
        )

    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
    # 阶段5：限流 + 成本配额预检 + 熔断（在 current_user 校验之后、开始流式之前）。
    _apply_request_guards(container, str(user["user_id"]))
    # 阶段6：输入内容安全检查（命中敏感词直接拦截）。
    _check_input_safety(container, payload.question)
    cancel_event = threading.Event()
    # T08：请求级用量采集器（SSE 流经 worker 线程与事件循环共享同一实例）。
    collector = UsageCollector()
    token = bind_usage_collector(collector)

    events = container.supervisor.stream_answer(
        payload.question,
        filters=filters,
        top_k=payload.top_k,
        request_id=request_id,
        session_id=payload.session_id,
        user_id=str(user["user_id"]),
        idempotency_key=payload.idempotency_key,
        regenerate_from_message_id=payload.regenerate_from_message_id,
        regeneration_instruction=payload.regeneration_instruction,
        cancel_event=cancel_event,
    )
    stream_started = time.perf_counter()
    return StreamingResponse(
        _encode_sse_async(
            events,
            request_id,
            cancel_event,
            stream_started,
            content_safety=getattr(container, "content_safety", None),
            cost_guard=getattr(container, "cost_guard", None),
            user_id=str(user["user_id"]),
            question=payload.question,
            collector=collector,
            reset_token=token,
            usage_repository=getattr(container, "usage_repository", None),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _encode_sse_async(
    events: Iterator[dict[str, Any]],
    request_id: str,
    cancel_event: threading.Event,
    started_at: float,
    content_safety: Any | None = None,
    cost_guard: Any | None = None,
    user_id: str = "",
    question: str = "",
    collector: Any | None = None,
    reset_token: Any | None = None,
    usage_repository: Any | None = None,
) -> Any:
    """异步桥接同步事件迭代器，并在客户端断开时设置取消事件。

    参数说明：
        content_safety: 可选内容安全实例；对 answer/delta 字段做输出打码。
        cost_guard: 可选成本配额守卫；流结束（含异常/取消）时按问题与已产出
            回答长度估算 token 并累加当日配额（尽力而为）。
        user_id: 当前用户编号（配额记账对象）。
        question: 用户问题原文（输入 token 估算依据）。
        collector: 请求级用量采集器；流结束时把明细落库。
        reset_token: bind_usage_collector 返回的 token；结束时恢复上下文绑定。
        usage_repository: 用量明细仓储（为空时只采集不落库）。
    """
    iterator = iter(events)
    sentinel = object()
    draft_parts: list[str] = []
    # T09：SSE 事件携带 Langfuse 真实 Trace ID（未启用时回退 request_id），
    # 使前端能与日志/指标/审计使用同一标识关联。
    trace_id = current_context().trace_id or request_id
    first_delta_at: float | None = None

    def next_event() -> Any:
        """线程中读取下一条事件，避免 StopIteration 穿透 Future。"""
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    final_status = 200
    cancelled = False
    try:
        while True:
            event = await asyncio.to_thread(next_event)
            if event is sentinel:
                break
            event = {**event, "request_id": request_id, "trace_id": trace_id}
            if content_safety is not None:
                for key in ("answer", "delta"):
                    if isinstance(event.get(key), str) and event[key]:
                        event[key] = content_safety.sanitize_output(event[key])
            # 阶段5：累积流式回答草稿（answer_reset 清空重放残留），供结束时估算配额。
            if event.get("type") == "delta":
                delta_text = event.get("text")
                if isinstance(delta_text, str) and delta_text:
                    draft_parts.append(delta_text)
                    if first_delta_at is None:
                        first_delta_at = time.perf_counter()
            elif event.get("type") == "answer_reset":
                draft_parts.clear()
            event_type = str(event.get("type") or "message")
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            yield f"event: {event_type}\ndata: {data}\n\n"
    except asyncio.CancelledError:
        # 客户端断开/取消：不污染熔断计数（用户取消不是模型故障），状态码记 499。
        final_status = 499
        cancelled = True
        cancel_event.set()
        raise
    except Exception:
        # 迭代器内部异常：状态码记 5xx；熔断计数由聊天客户端层负责（模型失败
        # 在 client 层已记录，非模型异常不应计入 dashscope 熔断）。
        final_status = 500
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        total_duration = time.perf_counter() - started_at
        record_request(
            "POST",
            "/api/query/stream",
            final_status,
            total_duration,
        )
        _record_stream_usage(cost_guard, user_id, question, draft_parts, collector=collector)
        # T09：记录首 token 时延、完整回答耗时与 SSE 结果/断连，供 SLO 看板使用。
        if first_delta_at is not None:
            record_ttft(first_delta_at - started_at)
        outcome = "cancelled" if cancelled else ("error" if final_status == 500 else "success")
        record_answer_duration(True, outcome, total_duration)
        if cancelled:
            record_sse_disconnect()
        record_sse_stream(outcome)
        # T08：把请求内采集的用量明细异步落库（不阻塞流关闭）；再恢复上下文绑定。
        if reset_token is not None:
            try:
                reset_usage_collector(reset_token)
            except Exception:  # noqa: BLE001 - 清理失败不影响指标
                pass
        if collector is not None and usage_repository is not None:
            events_out = collector.drain()
            if events_out:
                try:
                    written = await asyncio.to_thread(usage_repository.add_many, events_out)
                    UsageCollector.record_written(written)
                except Exception:  # noqa: BLE001 - 落库失败不影响流结束
                    pass


def _record_stream_usage(
    cost_guard: Any,
    user_id: str,
    question: str,
    draft_parts: list[str],
    collector: Any | None = None,
) -> None:
    """阶段5：流式结束时按问题与已产出回答长度估算 token 并累加当日配额（尽力而为）。

    参数说明：
        cost_guard: CostGuard 实例；为空时不记账。
        user_id: 当前用户编号。
        question: 用户问题原文。
        draft_parts: 流式过程中累积的回答草稿片段（answer_reset 已清空重放残留）。
        collector: 请求级用量采集器；非空时补一条字符估算用量事件（真实 usage 缺失时兜底）。
    """
    answer_text = "".join(draft_parts)
    input_tokens = max(1, len(question) // 2)
    output_tokens = len(answer_text) // 2
    if cost_guard is not None and user_id:
        cost_guard.record_usage(user_id, input_tokens, output_tokens)
    if collector is not None:
        collector.record_text_estimate(
            model="",
            kind="chat",
            question=question,
            answer=answer_text,
            status="success",
        )


def _apply_request_guards(container: Any, user_id: str) -> None:
    """阶段5：限流、成本配额、熔断三项预检；违规直接抛 HTTPException。

    参数说明：
        container: 服务容器。
        user_id: 当前用户编号。
    """
    rate_limiter = getattr(container, "rate_limiter", None)
    if rate_limiter is not None:
        try:
            rate_limiter.check(user_id)
        except RateLimitExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limit_exceeded", "message": str(exc)},
            ) from exc
    cost_guard = getattr(container, "cost_guard", None)
    if cost_guard is not None:
        try:
            cost_guard.check_quota(user_id)
        except CostQuotaExceeded as exc:
            raise HTTPException(
                status_code=429,
                detail={"code": "quota_exceeded", "message": str(exc)},
            ) from exc
    breaker: CircuitBreaker | None = getattr(container, "circuit_breaker", None)
    if breaker is not None and not breaker.allow("dashscope"):
        raise HTTPException(
            status_code=503,
            detail={"code": "circuit_open", "message": "外部模型服务暂不可用，请稍后再试"},
        )


def _record_usage_estimate(
    container: Any,
    user_id: str,
    question: str,
    result: Any,
    collector: Any | None = None,
) -> None:
    """阶段5：按问题与回答长度估算 token 用量并累加到当日配额（尽力而为）。

    参数说明：
        container: 服务容器。
        user_id: 当前用户编号。
        question: 用户问题原文。
        result: supervisor.answer 返回的响应结构。
        collector: 请求级用量采集器；非空时补一条字符估算用量事件。
    """
    cost_guard = getattr(container, "cost_guard", None)
    answer_text = ""
    if isinstance(result, dict):
        answer_text = str(result.get("answer") or "")
    input_tokens = max(1, len(question) // 2)
    output_tokens = len(answer_text) // 2
    if cost_guard is not None:
        cost_guard.record_usage(user_id, input_tokens, output_tokens)
    if collector is not None:
        collector.record_text_estimate(
            model="",
            kind="chat",
            question=question,
            answer=answer_text,
            status="success",
        )


async def _flush_usage_events(collector: Any | None, usage_repository: Any | None) -> None:
    """把请求级采集的用量明细异步落库（尽力而为，不阻塞主流程）。"""
    if collector is None or usage_repository is None:
        return
    events = collector.drain()
    if not events:
        return
    try:
        written = await asyncio.to_thread(usage_repository.add_many, events)
        UsageCollector.record_written(written)
    except Exception:  # noqa: BLE001 - 落库失败不影响主流程
        pass


def _check_input_safety(container: Any, question: str) -> None:
    """阶段6：输入内容安全检查；命中敏感词抛 422。

    参数说明：
        container: 服务容器。
        question: 用户问题原文。
    """
    safety = getattr(container, "content_safety", None)
    if safety is None:
        return
    try:
        safety.check_input(question)
    except ContentBlockedError as exc:
        from app.observability.metrics import record_content_blocked
        record_content_blocked("input")
        raise HTTPException(
            status_code=422,
            detail={"code": "content_blocked", "message": str(exc)},
        ) from exc


def _sanitize_answer_output(container: Any, result: Any) -> None:
    """阶段6：对非流式回答正文做输出打码（就地修改 result）。

    参数说明：
        container: 服务容器。
        result: supervisor.answer 返回的响应结构。
    """
    safety = getattr(container, "content_safety", None)
    if safety is None or not isinstance(result, dict):
        return
    answer = result.get("answer")
    if isinstance(answer, str) and answer:
        from app.observability.metrics import record_content_blocked
        cleaned = safety.sanitize_output(answer)
        if cleaned != answer:
            record_content_blocked("output")
            result["answer"] = cleaned
