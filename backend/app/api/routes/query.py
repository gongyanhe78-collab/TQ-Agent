"""运行期问答 HTTP 路由。"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Request

from app.api.dependencies import CurrentUserDep
from fastapi.responses import StreamingResponse

from app.api.schemas.query import QueryRequest
from app.observability.context import set_request_context
from app.observability.metrics import record_request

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
    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
    return await asyncio.to_thread(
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
    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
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
) -> Any:
    """异步桥接同步事件迭代器，并在客户端断开时设置取消事件。"""
    iterator = iter(events)
    sentinel = object()

    def next_event() -> Any:
        """线程中读取下一条事件，避免 StopIteration 穿透 Future。"""
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    try:
        while True:
            event = await asyncio.to_thread(next_event)
            if event is sentinel:
                break
            if request_id:
                event = {**event, "request_id": request_id}
            event_type = str(event.get("type") or "message")
            data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
            yield f"event: {event_type}\ndata: {data}\n\n"
    except asyncio.CancelledError:
        cancel_event.set()
        raise
    finally:
        cancel_event.set()
        record_request(
            "POST",
            "/api/query/stream",
            200,
            time.perf_counter() - started_at,
        )
