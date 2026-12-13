"""外部依赖熔断器（阶段5）：连续失败后快速失败并半开探测。

按依赖名（如 dashscope / web_search）维护进程内状态：
CLOSED 正常 -> 连续失败达到阈值 -> OPEN 拒绝全部请求 -> 超时后 HALF_OPEN
放行 1 个探测请求，成功回 CLOSED，失败回 OPEN。
"""

from __future__ import annotations

import threading
import time
from typing import Any

from app.observability.metrics import record_circuit_open


class CircuitOpenError(RuntimeError):
    """熔断打开：携带依赖名与降级文案。"""


class CircuitBreaker:
    """进程内熔断器。

    参数说明：
        fail_threshold: 连续失败多少次后打开。
        open_seconds: 打开后多久进入半开探测。
        half_open_max: 半开阶段最多放行几个探测请求。
        clock: 可选时钟函数（测试注入）。
    """

    def __init__(
        self,
        *,
        fail_threshold: int = 5,
        open_seconds: int = 30,
        half_open_max: int = 1,
        clock: Any | None = None,
    ) -> None:
        self.fail_threshold = max(1, int(fail_threshold))
        self.open_seconds = max(1, int(open_seconds))
        self.half_open_max = max(1, int(half_open_max))
        self.clock = clock or time.time
        self._lock = threading.RLock()
        self._states: dict[str, dict[str, Any]] = {}

    def _state(self, name: str) -> dict[str, Any]:
        """按依赖名取状态；首次访问初始化为 CLOSED。"""
        with self._lock:
            if name not in self._states:
                self._states[name] = {
                    "status": "closed",
                    "failures": 0,
                    "opened_at": 0.0,
                    "half_open_allowed": 0,
                }
            return self._states[name]

    def allow(self, name: str) -> bool:
        """判断当前是否允许发起请求。

        参数说明：
            name: 依赖名（dashscope / web_search）。
        返回：
            True 放行；False 表示熔断打开，调用方应快速失败。
        """
        state = self._state(name)
        with self._lock:
            status = state["status"]
            if status == "closed":
                return True
            if status == "open":
                if self.clock() - state["opened_at"] >= self.open_seconds:
                    state["status"] = "half_open"
                    state["half_open_allowed"] = 0
                    return True
                return False
            # half_open：只放行不超过 half_open_max 的探测请求。
            if state["half_open_allowed"] < self.half_open_max:
                state["half_open_allowed"] += 1
                return True
            return False

    def record_success(self, name: str) -> None:
        """记录一次成功：回到 CLOSED 并清零失败计数。"""
        state = self._state(name)
        with self._lock:
            state["status"] = "closed"
            state["failures"] = 0
            state["opened_at"] = 0.0
            state["half_open_allowed"] = 0

    def record_failure(self, name: str) -> None:
        """记录一次失败：连续失败达到阈值后打开熔断。"""
        state = self._state(name)
        with self._lock:
            state["failures"] += 1
            if state["failures"] >= self.fail_threshold:
                state["status"] = "open"
                state["opened_at"] = self.clock()
                state["half_open_allowed"] = 0
                record_circuit_open(name)

    def status(self, name: str) -> dict[str, Any]:
        """返回当前状态（用于观测）。"""
        state = self._state(name)
        with self._lock:
            return {
                "name": name,
                "status": state["status"],
                "failures": state["failures"],
            }


__all__ = ["CircuitBreaker", "CircuitOpenError"]
