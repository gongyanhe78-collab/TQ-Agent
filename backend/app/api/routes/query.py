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
from app.observability.context import set_request_context
from app.observability.metrics import record_request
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
    breaker: CircuitBreaker | None = getattr(container, "circuit_breaker", None)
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
    except Exception:
        if breaker is not None:
            breaker.record_failure("dashscope")
        raise
    if breaker is not None:
        breaker.record_success("dashscope")
    _record_usage_estimate(container, str(user["user_id"]), payload.question, result)
    _sanitize_answer_output(container, result)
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
            breaker=getattr(container, "circuit_breaker", None),
            content_safety=getattr(container, "content_safety", None),
            cost_guard=getattr(container, "cost_guard", None),
            user_id=str(user["user_id"]),
            question=payload.question,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _encode_sse(
    events: Iterator[dict[str, Any]],
    request_id: str = "",
) -> Iterator[str]:
    """把问答事件编码为浏览器可消费的 SSE 文本，每个事件注入贯穿 request_id。

    参数说明：
        events: QuestionAnswerAgent 产生的 retrieval/delta/done 事件。
        request_id: HTTP 请求贯穿 ID，注入每个事件供前端逐步展示 trace。
    """
    for event in events:
        if request_id:
            event = {**event, "request_id": request_id}
        event_type = str(event.get("type") or "message")
        data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        yield f"event: {event_type}\ndata: {data}\n\n"


async def _encode_sse_async(
    events: Iterator[dict[str, Any]],
    request_id: str,
    cancel_event: threading.Event,
    started_at: float,
    breaker: CircuitBreaker | None = None,
    content_safety: Any | None = None,
    cost_guard: Any | None = None,
    user_id: str = "",
    question: str = "",
) -> Any:
    """异步桥接同步事件迭代器，并在客户端断开时设置取消事件。

    参数说明：
        breaker: 可选熔断器；迭代正常结束记录成功，异常记录失败，
            客户端取消不更新熔断状态。
        content_safety: 可选内容安全实例；对 answer/delta 字段做输出打码。
        cost_guard: 可选成本配额守卫；流结束（含异常/取消）时按问题与已产出
            回答长度估算 token 并累加当日配额（尽力而为）。
        user_id: 当前用户编号（配额记账对象）。
        question: 用户问题原文（输入 token 估算依据）。
    """
    iterator = iter(events)
    sentinel = object()
    draft_parts: list[str] = []

    def next_event() -> Any:
        """线程中读取下一条事件，避免 StopIteration 穿透 Future。"""
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    final_status = 200
    try:
        while True:
            event = await asyncio.to_thread(next_event)
            if event is sentinel:
                break
            if request_id:
                event = {**event, "request_id": request_id}
            if content_safety is not None:
                for key in ("answer", "delta"):
                    if isinstance(event.get(key), str) and event[key]:
                        event[key] = content_safety.sanitize_output(event[key])
            # 阶段5：累积流式回答草稿（answer_reset 清空重放残留），供结束时估算配额。
            if event.get("type") == "delta":
                delta_text = event.get("text")
                if isinstance(delta_text, str) and delta_text:
                    draft_parts.append(delta_text)
            elif event.get("type") == "answer_reset":
                draft_parts.clear()
            event_type = str(event.get("type") or "message")
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            yield f"event: {event_type}\ndata: {data}\n\n"
        # 正常结束：流完整发送，记录熔断成功（失败计数清零）。
        if breaker is not None:
            breaker.record_success("dashscope")
    except asyncio.CancelledError:
        # 客户端断开/取消：不污染熔断计数（用户取消不是模型故障），状态码记 499。
        final_status = 499
        cancel_event.set()
        raise
    except Exception:
        # 迭代器内部异常（模型/检索失败）：记录熔断失败，保持连续失败计数。
        final_status = 500
        if breaker is not None:
            breaker.record_failure("dashscope")
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        record_request(
            "POST",
            "/api/query/stream",
            final_status,
            time.perf_counter() - started_at,
        )
        _record_stream_usage(cost_guard, user_id, question, draft_parts)


def _record_stream_usage(cost_guard: Any, user_id: str, question: str, draft_parts: list[str]) -> None:
    """阶段5：流式结束时按问题与已产出回答长度估算 token 并累加当日配额（尽力而为）。

    参数说明：
        cost_guard: CostGuard 实例；为空时不记账。
        user_id: 当前用户编号。
        question: 用户问题原文。
        draft_parts: 流式过程中累积的回答草稿片段（answer_reset 已清空重放残留）。
    """
    if cost_guard is None or not user_id:
        return
    answer_text = "".join(draft_parts)
    input_tokens = max(1, len(question) // 2)
    output_tokens = len(answer_text) // 2
    cost_guard.record_usage(user_id, input_tokens, output_tokens)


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


def _record_usage_estimate(container: Any, user_id: str, question: str, result: Any) -> None:
    """阶段5：按问题与回答长度估算 token 用量并累加到当日配额（尽力而为）。

    参数说明：
        container: 服务容器。
        user_id: 当前用户编号。
        question: 用户问题原文。
        result: supervisor.answer 返回的响应结构。
    """
    cost_guard = getattr(container, "cost_guard", None)
    if cost_guard is None:
        return
    answer_text = ""
    if isinstance(result, dict):
        answer_text = str(result.get("answer") or "")
    input_tokens = max(1, len(question) // 2)
    output_tokens = len(answer_text) // 2
    cost_guard.record_usage(user_id, input_tokens, output_tokens)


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
