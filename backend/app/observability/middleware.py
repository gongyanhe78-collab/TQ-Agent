"""HTTP 指标中间件。"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import Request, Response

from app.observability.metrics import record_request


async def metrics_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """记录请求状态与耗时；不读取请求正文。"""
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        record_request(
            request.method,
            request.url.path,
            500,
            time.perf_counter() - started,
        )
        raise
    # SSE 的 call_next 只等待响应头，真实流耗时由流生成器结束时记录。
    if request.url.path != "/api/query/stream":
        record_request(
            request.method,
            request.url.path,
            response.status_code,
            time.perf_counter() - started,
        )
    return response


__all__ = ["metrics_middleware"]
