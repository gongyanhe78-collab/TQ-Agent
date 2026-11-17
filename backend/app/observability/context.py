"""请求级日志上下文。"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestContext:
    """一次请求的日志关联字段。

    参数说明：
        request_id: HTTP 请求编号。
        trace_id: Langfuse trace 编号。
        user_id: 当前用户编号。
        session_id: 当前会话编号。
        run_id: 当前 Agent 运行编号。
    """

    request_id: str = ""
    trace_id: str = ""
    user_id: str = ""
    session_id: str = ""
    run_id: str = ""


_CONTEXT: ContextVar[RequestContext] = ContextVar(
    "observability_request_context",
    default=RequestContext(),
)


def set_request_context(**values: str) -> None:
    """合并并设置当前请求关联字段。"""
    current = _CONTEXT.get()
    _CONTEXT.set(
        RequestContext(
            request_id=str(values.get("request_id", current.request_id)),
            trace_id=str(values.get("trace_id", current.trace_id)),
            user_id=str(values.get("user_id", current.user_id)),
            session_id=str(values.get("session_id", current.session_id)),
            run_id=str(values.get("run_id", current.run_id)),
        )
    )


def current_context() -> RequestContext:
    """返回当前执行上下文。"""
    return _CONTEXT.get()


__all__ = ["RequestContext", "current_context", "set_request_context"]
