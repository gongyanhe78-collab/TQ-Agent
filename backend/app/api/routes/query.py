"""运行期问答 HTTP 路由。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Request

from app.api.dependencies import CurrentUserDep
from fastapi.responses import StreamingResponse

from app.api.schemas.query import QueryRequest

router = APIRouter(prefix="/api/query", tags=["query"])


@router.post("")
def answer_query(payload: QueryRequest, request: Request, user: CurrentUserDep) -> dict[str, Any]:
    """执行一次非流式证据约束问答（Supervisor 主 Agent 调度）。

    参数说明：
        payload: 用户问题、候选数量与可选结构化过滤。
        request: FastAPI 请求，用于读取进程级服务容器。
    """
    container = request.app.state.container
    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
    return container.supervisor.answer(
        payload.question,
        filters=filters,
        top_k=payload.top_k,
        request_id=request_id,
        session_id=payload.session_id,
        user_id=str(user["user_id"]),
    )


@router.post("/stream")
def stream_query(payload: QueryRequest, request: Request, user: CurrentUserDep) -> StreamingResponse:
    """以 SSE 输出检索证据、回答增量与最终引用（Supervisor 主 Agent 调度）。

    参数说明：
        payload: 用户问题、候选数量与可选结构化过滤。
        request: FastAPI 请求，用于读取进程级服务容器。
    """
    container = request.app.state.container
    filters = payload.filters.to_domain() if payload.filters else None
    request_id = getattr(request.state, "request_id", "") or ""
    events = container.supervisor.stream_answer(
        payload.question,
        filters=filters,
        top_k=payload.top_k,
        request_id=request_id,
        session_id=payload.session_id,
        user_id=str(user["user_id"]),
    )
    return StreamingResponse(
        _encode_sse(events, request_id),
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
