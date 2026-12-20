"""T08 请求级用量采集器：进程内收集模型调用明细，请求结束批量落库。"""

from __future__ import annotations

import threading
from contextvars import ContextVar, Token
from datetime import datetime
from typing import Any
from uuid import uuid4

from app.observability.context import current_context
from app.observability.metrics import record_usage_drop, record_usage_written
from app.services.cost.pricing import estimate_cost, record_usage_source
from app.services.cost.token_estimator import estimate_tokens
from app.services.cost.usage_models import ModelUsageEvent

_COLLECTOR_VAR: ContextVar["UsageCollector | None"] = ContextVar(
    "risk_usage_collector",
    default=None,
)


def current_usage_collector() -> "UsageCollector | None":
    """返回当前请求绑定的用量采集器；未绑定返回 None。"""
    return _COLLECTOR_VAR.get()


def bind_usage_collector(collector: "UsageCollector | None") -> Token:
    """绑定请求级用量采集器，返回可 reset 的 token。"""
    return _COLLECTOR_VAR.set(collector)


def reset_usage_collector(token: Token) -> None:
    """恢复用量采集器绑定到绑定前的值。"""
    _COLLECTOR_VAR.reset(token)


class UsageCollector:
    """线程安全的请求级用量事件收集器。

    参数说明：
        capacity: 单请求最多收集事件数，超出后丢弃并计数。
    """

    def __init__(self, capacity: int = 200) -> None:
        self.capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._events: list[ModelUsageEvent] = []

    def record(
        self,
        *,
        model: str,
        kind: str,
        input_tokens: int,
        output_tokens: int,
        token_source: str = "unknown",
        duration_seconds: float = 0.0,
        status: str = "success",
        session_id: str = "",
        run_id: str = "",
        created_at: datetime | None = None,
    ) -> None:
        """记录一次模型调用明细（线程安全）。

        参数说明：
            model: 模型名。
            kind: 调用类型（chat/embedding/rerank/...）。
            input_tokens/output_tokens: 输入/输出 token 数。
            token_source: provider/estimate/unknown。
            duration_seconds: 调用耗时（秒）。
            status: success/error/timeout/cancelled。
            session_id/run_id: 归因维度；为空时从请求上下文读取。
            created_at: 事件时间；为空时取当前时间。
        """
        source = token_source if token_source in {"provider", "estimate", "unknown"} else "unknown"
        context = current_context()
        event = ModelUsageEvent(
            event_id=str(uuid4()),
            user_id=context.user_id or "anonymous",
            org_id=context.org_id or "default",
            session_id=session_id or context.session_id or "",
            run_id=run_id or context.run_id or "",
            trace_id=context.trace_id or "",
            request_id=context.request_id or "",
            model=str(model or ""),
            kind=str(kind or "other"),
            token_source=source,
            input_tokens=max(0, int(input_tokens or 0)),
            output_tokens=max(0, int(output_tokens or 0)),
            estimated_cost=estimate_cost(
                model, kind, int(input_tokens or 0), int(output_tokens or 0)
            ),
            duration_seconds=max(0.0, float(duration_seconds or 0.0)),
            status=str(status or "success"),
            created_at=created_at or datetime.now(),
        )
        record_usage_source(source, event.kind)
        with self._lock:
            if len(self._events) >= self.capacity:
                record_usage_drop("capacity")
                return
            self._events.append(event)

    def record_text_estimate(
        self,
        *,
        model: str,
        kind: str,
        question: str,
        answer: str,
        context_text: str = "",
        duration_seconds: float = 0.0,
        status: str = "success",
    ) -> None:
        """按文本长度估算一次问答的用量并记录（缺失真实 usage 时的兜底）。"""
        input_tokens, output_tokens = (
            estimate_tokens(question) + estimate_tokens(context_text),
            estimate_tokens(answer),
        )
        self.record(
            model=model,
            kind=kind,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_source="estimate",
            duration_seconds=duration_seconds,
            status=status,
        )

    def drain(self) -> list[ModelUsageEvent]:
        """取出并清空已收集事件（请求结束时调用一次）。"""
        with self._lock:
            events = self._events
            self._events = []
        return events

    def count(self) -> int:
        """返回当前已收集事件数。"""
        with self._lock:
            return len(self._events)

    @staticmethod
    def record_written(count: int) -> None:
        """记录成功写入数量指标。"""
        record_usage_written(count)


__all__ = [
    "UsageCollector",
    "bind_usage_collector",
    "current_usage_collector",
    "reset_usage_collector",
]
