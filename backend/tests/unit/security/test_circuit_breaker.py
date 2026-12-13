"""熔断器测试（阶段5，注入假时钟）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.security.circuit_breaker import CircuitBreaker


class FakeClock:
    """可控时钟。"""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CircuitBreakerTest(unittest.TestCase):
    """连续失败打开、超时半开、成功闭合。"""

    def test_open_after_threshold(self) -> None:
        """达到失败阈值后 allow 返回 False。"""
        clock = FakeClock()
        breaker = CircuitBreaker(fail_threshold=3, open_seconds=30, half_open_max=1, clock=clock)
        for _ in range(3):
            breaker.record_failure("dashscope")
        self.assertFalse(breaker.allow("dashscope"))

    def test_half_open_recovers_on_success(self) -> None:
        """打开超时后半开放行探测，成功即闭合。"""
        clock = FakeClock()
        breaker = CircuitBreaker(fail_threshold=2, open_seconds=10, half_open_max=1, clock=clock)
        breaker.record_failure("dashscope")
        breaker.record_failure("dashscope")
        self.assertFalse(breaker.allow("dashscope"))
        clock.advance(11)
        self.assertTrue(breaker.allow("dashscope"))
        breaker.record_success("dashscope")
        self.assertTrue(breaker.allow("dashscope"))
        self.assertEqual(breaker.status("dashscope")["status"], "closed")

    def test_half_open_failure_reopens(self) -> None:
        """半开探测失败则回到打开状态。"""
        clock = FakeClock()
        breaker = CircuitBreaker(fail_threshold=2, open_seconds=10, half_open_max=1, clock=clock)
        breaker.record_failure("dashscope")
        breaker.record_failure("dashscope")
        clock.advance(11)
        self.assertTrue(breaker.allow("dashscope"))
        breaker.record_failure("dashscope")
        self.assertFalse(breaker.allow("dashscope"))


if __name__ == "__main__":
    unittest.main()
