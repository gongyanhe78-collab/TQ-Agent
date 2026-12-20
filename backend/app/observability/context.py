"""请求级观测上下文：TraceState 与任务局部作用域（T09 统一标识）。"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class TraceState:
    """请求级共享状态：由 HTTP 中间件创建，所有子任务共享同一引用。

    参数说明：
        request_id: HTTP 请求关联 ID。
        trace_id: Langfuse 真实 Trace ID；未启用时为空字符串。
        user_id: 当前用户编号。
        org_id: 组织编号，预留多租户维度。
    """

    request_id: str = ""
    trace_id: str = ""
    user_id: str = ""
    org_id: str = "default"


@dataclass(frozen=True)
class ContextSnapshot:
    """任务局部只读快照：用于日志、Span 与成本维度归因。"""

    session_id: str = ""
    run_id: str = ""
    agent_type: str = ""
    route: str = ""
    stage: str = ""
    span_id: str = ""


@dataclass(frozen=True)
class RequestContext:
    """兼容旧调用方的请求关联字段（日志格式器读取）。"""

    request_id: str = ""
    trace_id: str = ""
    user_id: str = ""
    session_id: str = ""
    run_id: str = ""
    org_id: str = "default"
    agent_type: str = ""
    route: str = ""
    stage: str = ""
    span_id: str = ""


_STATE_VAR: contextvars.ContextVar[TraceState | None] = contextvars.ContextVar(
    "risk_observability_trace_state",
    default=None,
)
_SNAPSHOT_VAR: contextvars.ContextVar[ContextSnapshot] = contextvars.ContextVar(
    "risk_observability_context_snapshot",
    default=ContextSnapshot(),
)


def request_state() -> TraceState:
    """返回当前请求级 TraceState；不存在时创建临时状态（避免调用方报错）。"""
    state = _STATE_VAR.get()
    if state is None:
        state = TraceState()
        _STATE_VAR.set(state)
    return state


def bind_request_context(
    request_id: str,
    *,
    trace_id: str = "",
    user_id: str = "",
    org_id: str = "default",
) -> contextvars.Token:
    """绑定一次请求的共享状态，返回可 reset 的 token。

    参数说明：
        request_id: HTTP 请求 ID。
        trace_id: 初始 Trace ID（通常为空，由 Langfuse 根节点回写）。
        user_id: 用户编号。
        org_id: 组织编号。
    返回：
        contextvars.Token，请求结束时调用 reset(token) 清理。
    """
    state = TraceState(
        request_id=str(request_id or ""),
        trace_id=str(trace_id or ""),
        user_id=str(user_id or ""),
        org_id=str(org_id or "default"),
    )
    return _STATE_VAR.set(state)


def set_trace_id(trace_id: str) -> None:
    """把 Langfuse 真实 Trace ID 写入当前请求共享状态。"""
    request_state().trace_id = str(trace_id or "")


def reset_request_context(token: contextvars.Token) -> None:
    """恢复请求级共享状态到绑定前的值（请求结束时调用）。"""
    _STATE_VAR.reset(token)


def bind_identity(user_id: str, org_id: str = "default") -> None:
    """写入当前用户与组织信息（认证依赖中调用）。"""
    state = request_state()
    state.user_id = str(user_id or "")
    state.org_id = str(org_id or "default")


def set_request_context(**values: str) -> None:
    """兼容旧调用：把 request_id/trace_id/user_id/session_id 写入上下文。

    说明：
        trace_id 只在旧语义下使用；新代码请使用 bind_request_context。
    """
    state = request_state()
    if values.get("request_id") is not None:
        state.request_id = str(values["request_id"])
    if values.get("trace_id") is not None:
        state.trace_id = str(values["trace_id"])
    if values.get("user_id") is not None:
        state.user_id = str(values["user_id"])
    snapshot = _SNAPSHOT_VAR.get()
    _SNAPSHOT_VAR.set(
        ContextSnapshot(
            session_id=(
                str(values["session_id"])
                if values.get("session_id") is not None
                else snapshot.session_id
            ),
            run_id=(
                str(values["run_id"])
                if values.get("run_id") is not None
                else snapshot.run_id
            ),
            agent_type=snapshot.agent_type,
            route=snapshot.route,
            stage=snapshot.stage,
            span_id=snapshot.span_id,
        )
    )


@contextmanager
def context_scope(
    *,
    session_id: str = "",
    run_id: str = "",
    agent_type: str = "",
    route: str = "",
    stage: str = "",
    span_id: str = "",
) -> Iterator[None]:
    """设置任务局部观测维度，退出时恢复父级快照。

    参数说明：
        session_id: 会话编号。
        run_id: Agent 运行编号。
        agent_type: Agent 类型（supervisor/pg_agent/...）。
        route: 业务路由。
        stage: 执行阶段。
        span_id: 当前 Span ID。
    """
    previous = _SNAPSHOT_VAR.get()
    token = _SNAPSHOT_VAR.set(
        ContextSnapshot(
            session_id=str(session_id or previous.session_id),
            run_id=str(run_id or previous.run_id),
            agent_type=str(agent_type or previous.agent_type),
            route=str(route or previous.route),
            stage=str(stage or previous.stage),
            span_id=str(span_id or previous.span_id),
        )
    )
    try:
        yield
    finally:
        _SNAPSHOT_VAR.reset(token)


def current_context() -> RequestContext:
    """返回当前请求的完整关联字段（请求级 + 任务局部）。"""
    state = request_state()
    snapshot = _SNAPSHOT_VAR.get()
    return RequestContext(
        request_id=state.request_id,
        trace_id=state.trace_id,
        user_id=state.user_id,
        org_id=state.org_id,
        session_id=snapshot.session_id,
        run_id=snapshot.run_id,
        agent_type=snapshot.agent_type,
        route=snapshot.route,
        stage=snapshot.stage,
        span_id=snapshot.span_id,
    )


def capture_context() -> contextvars.Context:
    """返回当前 contextvars 副本，供线程池/SSE/后台任务复用。"""
    return contextvars.copy_context()


def run_in_context(
    ctx: contextvars.Context,
    fn: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """在指定上下文中执行函数（跨线程恢复 request/trace 关联）。"""
    return ctx.run(fn, *args, **kwargs)


__all__ = [
    "ContextSnapshot",
    "RequestContext",
    "TraceState",
    "bind_identity",
    "bind_request_context",
    "capture_context",
    "context_scope",
    "current_context",
    "reset_request_context",
    "request_state",
    "run_in_context",
    "set_request_context",
    "set_trace_id",
]
