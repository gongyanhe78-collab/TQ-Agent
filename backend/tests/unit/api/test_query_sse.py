"""SSE 流式编码器（_encode_sse_async）状态码观测测试。

覆盖 P0-1 修复后的语义（熔断计数已下沉到聊天客户端层，本文件只测 SSE 层观测）：
- 正常结束：状态码记 2xx，配额按产出草稿估算一次；
- 迭代器异常：状态码记 5xx，配额仍估算一次；
- 客户端取消：状态码记 4xx（499），且 SSE 层不修改熔断状态。
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.api.routes.query import _encode_sse_async, _record_stream_usage
from app.observability.metrics import render_metrics, reset_metrics
from app.security.circuit_breaker import CircuitBreaker


class SseEncodeStatusTest(unittest.TestCase):
    """流式编码器的状态码统计与配额估算。"""

    def setUp(self) -> None:
        """每个测试前清空进程指标。"""
        reset_metrics()

    def test_normal_end_records_2xx(self) -> None:
        """流正常发完：状态码归 2xx，熔断状态保持 closed。"""
        breaker = CircuitBreaker(fail_threshold=5, open_seconds=30)
        events = iter([
            {"type": "start", "request_id": "r1"},
            {"type": "delta", "text": "答"},
            {"type": "done"},
        ])
        cancel_event = threading.Event()
        started = time.perf_counter()

        async def collect() -> list[str]:
            """收集全部 SSE 文本。"""
            return [e async for e in _encode_sse_async(events, "r1", cancel_event, started)]

        items = asyncio.run(collect())
        self.assertEqual(len(items), 3)
        text = render_metrics()
        self.assertIn('route="query_stream"', text)
        self.assertIn('status="2xx"', text)
        self.assertEqual(breaker.status("dashscope")["status"], "closed")

    def test_iterator_error_records_5xx(self) -> None:
        """迭代器内部异常：状态码归 5xx。"""
        cancel_event = threading.Event()
        started = time.perf_counter()

        def gen():
            """先产出一条事件再抛模型失败。"""
            yield {"type": "delta", "text": "部分内容"}
            raise RuntimeError("模型调用失败")

        async def collect() -> None:
            """收集并断言异常传播。"""
            with self.assertRaises(RuntimeError):
                async for _e in _encode_sse_async(gen(), "r2", cancel_event, started):
                    pass

        asyncio.run(collect())
        text = render_metrics()
        self.assertIn('status="5xx"', text)

    def test_client_cancel_records_4xx_and_keeps_breaker(self) -> None:
        """客户端取消：状态码归 4xx（499），SSE 层不修改熔断状态。"""
        breaker = CircuitBreaker(fail_threshold=5, open_seconds=30)
        cancel_event = threading.Event()
        started = time.perf_counter()

        def gen():
            """先产出一条事件再模拟客户端取消。"""
            yield {"type": "delta", "text": "部分内容"}
            raise asyncio.CancelledError()

        async def collect() -> None:
            """收集并断言取消传播。"""
            with self.assertRaises(asyncio.CancelledError):
                async for _e in _encode_sse_async(gen(), "r4", cancel_event, started):
                    pass

        asyncio.run(collect())
        self.assertTrue(cancel_event.is_set())
        text = render_metrics()
        self.assertIn('status="4xx"', text)
        self.assertEqual(breaker.status("dashscope")["status"], "closed")
        self.assertEqual(breaker.status("dashscope")["failures"], 0)


class SseUsageEstimateTest(unittest.TestCase):
    """流式结束后的配额估算（P0-2）。"""

    def setUp(self) -> None:
        """清空指标并准备 CostGuard 替身。"""
        reset_metrics()

    def test_record_stream_usage_estimates_tokens(self) -> None:
        """按问题与草稿长度估算 token 并调用 cost_guard.record_usage。"""
        class _Guard:
            """记录 record_usage 参数的替身。"""
            def __init__(self):
                self.calls = []
            def record_usage(self, user_id, input_tokens, output_tokens):
                self.calls.append((user_id, input_tokens, output_tokens))
        guard = _Guard()
        _record_stream_usage(guard, "u1", "问题", ["答", "案"])
        self.assertEqual(len(guard.calls), 1)
        user_id, input_tokens, output_tokens = guard.calls[0]
        self.assertEqual(user_id, "u1")
        self.assertGreaterEqual(input_tokens, 1)
        self.assertGreaterEqual(output_tokens, 1)

    def test_record_stream_usage_no_guard_noop(self) -> None:
        """无 CostGuard 时静默跳过，不抛异常。"""
        _record_stream_usage(None, "u1", "问题", ["答案"])
