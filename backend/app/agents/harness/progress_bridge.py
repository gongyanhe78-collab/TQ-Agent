"""子 Agent 内部细粒度进度 → SSE 桥接（上下文变量）。

背景：相似个例匹配的 8 节点 LangGraph 是长管线（约 30s），执行期间 Langfuse
回调只能给出"工具开始/结束"两个事件，前端停留在"正在调用工具"一行干等。
这里用 ContextVar 存放"当前请求"的进度回调：Deep 图在流式工作线程内同步执行，
smart_case_match_search 工具在同一线程内读取该回调并透传给
SmartCaseMatchAgent.run(on_progress=...)，从而把节点内部的 progress.update
快照实时推到 SSE 队列（前端展示"正在提炼第 2/3 个相似个例"）。
"""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Callable

# 进度回调签名：收到 {"node", "message", "percentage", "updated_at_ms"} 快照 dict。
_PROGRESS_SINK: ContextVar[Callable[[dict[str, Any]], None] | None] = ContextVar(
    "deep_progress_sink", default=None
)


def set_progress_sink(callback: Callable[[dict[str, Any]], None] | None) -> Token:
    """设置当前线程/上下文的进度回调，返回重置令牌。

    参数说明：
        callback: 收到进度快照时调用的回调；None 表示当前上下文不推送进度。
    返回：
        contextvars.Token，调用方必须用 reset_progress_sink(token) 恢复。
    """
    return _PROGRESS_SINK.set(callback)


def reset_progress_sink(token: Token) -> None:
    """恢复上一层的进度回调（调用方必须在 finally 中执行）。"""
    _PROGRESS_SINK.reset(token)


def get_progress_sink() -> Callable[[dict[str, Any]], None] | None:
    """读取当前上下文的进度回调；无则返回 None（工具静默不推送）。"""
    return _PROGRESS_SINK.get()
