"""Deep Agent 图内客户端取消支持。"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from langchain.agents.middleware import AgentMiddleware


class CancelledByClientError(RuntimeError):
    """客户端断开后用于中断图内模型或工具调用。"""


_CANCEL_EVENT: ContextVar[Any | None] = ContextVar(
    "agent_cancel_event",
    default=None,
)


def current_cancel_event() -> Any | None:
    """返回当前 Agent 执行上下文的取消事件。"""
    return _CANCEL_EVENT.get()


@contextmanager
def cancellation_scope(cancel_event: Any | None) -> Iterator[None]:
    """在单次图调用期间绑定取消事件。"""
    token = _CANCEL_EVENT.set(cancel_event)
    try:
        yield
    finally:
        _CANCEL_EVENT.reset(token)


def raise_if_cancelled() -> None:
    """若客户端已断开则立即抛出取消异常。"""
    event = _CANCEL_EVENT.get()
    if event is not None and event.is_set():
        raise CancelledByClientError("cancelled_by_client")


class CancellationMiddleware(AgentMiddleware):
    """在每次模型和工具调用前检查客户端取消事件。"""

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        """同步模型调用前检查取消。"""
        raise_if_cancelled()
        return handler(request)

    async def awrap_model_call(self, request: Any, handler: Any) -> Any:
        """异步模型调用前检查取消。"""
        raise_if_cancelled()
        return await handler(request)

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        """同步工具调用前检查取消。"""
        raise_if_cancelled()
        return handler(request)

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        """异步工具调用前检查取消。"""
        raise_if_cancelled()
        return await handler(request)


__all__ = [
    "CancellationMiddleware",
    "CancelledByClientError",
    "cancellation_scope",
    "current_cancel_event",
    "raise_if_cancelled",
]
