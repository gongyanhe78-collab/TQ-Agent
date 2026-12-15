"""SSE 流式编码器（_encode_sse_async）熔断与状态码测试（P0-1）。

覆盖修复后的语义：
- 正常结束：record_success 被调用，指标记 2xx；
- 迭代器异常：record_failure 被调用（不再被 finally 无条件 success 覆盖），指标记 5xx；
- 客户端取消：不更新熔断状态（用户取消不是模型故障），指标记 4xx。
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


class SseEncodeCircuitTest(unittest.TestCase):
    """流式编码器的熔断记录与状态码统计。"""

    def setUp(self) -> None:
        """每个测试前清空进程指标。"""
        reset_metrics()

    def test_normal_end_records_success_and_2xx(self) -> None:
        """流正常发完：记录熔断成功，状态码归 2xx。"""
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
            return [e async for e in _encode_sse_async(events, "r1", cancel_event, started, breaker=breaker)]

        items = asyncio.run(collect())
        self.assertEqual(len(items), 3)
        # 正常结束应触发 record_success：熔断保持 closed、失败计数为 0。
        self.assertEqual(breaker.status("dashscope")["status"], "closed")
        self.assertEqual(breaker.status("dashscope")["failures"], 0)
        text = render_metrics()
        self.assertIn('route="query_stream"', text)
        self.assertIn('status="2xx"', text)

    def test_iterator_error_records_failure_and_5xx(self) -> None:
        """迭代器内部异常（模型/检索失败）：记录熔断失败，状态码归 5xx。"""
        breaker = CircuitBreaker(fail_threshold=5, open_seconds=30)
        cancel_event = threading.Event()
        started = time.perf_counter()

        def gen():
            """先产出一条事件再抛模型失败。"""
            yield {"type": "delta", "text": "部分内容"}
            raise RuntimeError("模型调用失败")

        async def collect() -> None:
            """收集并断言异常传播。"""
            with self.assertRaises(RuntimeError):
                async for _e in _encode_sse_async(gen(), "r2", cancel_event, started, breaker=breaker):
                    pass

        asyncio.run(collect())
        # 失败计数应保留（修复前会被 finally 无条件 success 清零）。
        self.assertEqual(breaker.status("dashscope")["failures"], 1)
        self.assertEqual(breaker.status("dashscope")["status"], "closed")
        text = render_metrics()
        self.assertIn('status="5xx"', text)

    def test_repeated_stream_failures_open_breaker(self) -> None:
        """连续 5 次流式失败后熔断应打开（修复前该场景永不打开）。"""
        breaker = CircuitBreaker(fail_threshold=5, open_seconds=30)
        cancel_event = threading.Event()
        started = time.perf_counter()

        def failing_gen():
            """每次迭代都抛模型失败。"""
            raise RuntimeError("模型调用失败")
            yield  # pragma: no cover

        async def run_once() -> None:
            """执行一次失败流。"""
            with self.assertRaises(RuntimeError):
                async for _e in _encode_sse_async(failing_gen(), "r3", cancel_event, started, breaker=breaker):
                    pass

        for _ in range(5):
            asyncio.run(run_once())
        # 达到失败阈值后应处于打开状态。
        self.assertEqual(breaker.status("dashscope")["status"], "open")
        self.assertFalse(breaker.allow("dashscope"))

    def test_client_cancel_keeps_breaker_state_and_4xx(self) -> None:
        """客户端取消：不更新熔断状态（保持 closed/failures=0），状态码归 4xx。"""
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
                async for _e in _encode_sse_async(gen(), "r4", cancel_event, started, breaker=breaker):
                    pass

        asyncio.run(collect())
        # 取消不应计入失败，也不应触发 success 覆盖。
        self.assertEqual(breaker.status("dashscope")["failures"], 0)
        self.assertEqual(breaker.status("dashscope")["status"], "closed")
        text = render_metrics()
        self.assertIn('status="4xx"', text)

    def test_stream_usage_recorded_once_with_final_draft(self) -> None:
        """流式回答按最终草稿估算 token 且只记录一次（answer_reset 重放不重复计）。"""
        import unittest.mock as mock

        cost_guard = mock.MagicMock()
        events = iter([
            {"type": "delta", "text": "流式增量A"},
            {"type": "delta", "text": "流式增量B"},
            {"type": "answer_reset"},
            {"type": "delta", "text": "最终答案第一段"},
            {"type": "delta", "text": "最终答案第二段"},
            {"type": "done"},
        ])
        cancel_event = threading.Event()
        started = time.perf_counter()
        question = "2023年山西暴雨个例有哪些？"

        async def collect() -> list[str]:
            """收集全部 SSE 文本。"""
            return [e async for e in _encode_sse_async(
                events, "r5", cancel_event, started,
                breaker=None, content_safety=None,
                cost_guard=cost_guard, user_id="u-1", question=question,
            )]

        asyncio.run(collect())
        cost_guard.record_usage.assert_called_once()
        args = cost_guard.record_usage.call_args[0]
        self.assertEqual(args[0], "u-1")
        self.assertEqual(args[1], max(1, len(question) // 2))
        final_draft = "最终答案第一段" + "最终答案第二段"
        self.assertEqual(args[2], len(final_draft) // 2)

    def test_stream_usage_recorded_on_error(self) -> None:
        """异常结束也按已产出内容记录一次配额（尽力而为）。"""
        import unittest.mock as mock

        cost_guard = mock.MagicMock()

        def gen():
            """先产出一条事件再抛模型失败。"""
            yield {"type": "delta", "text": "部分内容"}
            raise RuntimeError("模型失败")

        cancel_event = threading.Event()
        started = time.perf_counter()

        async def collect() -> None:
            """收集并断言异常传播。"""
            with self.assertRaises(RuntimeError):
                async for _e in _encode_sse_async(
                    gen(), "r6", cancel_event, started,
                    breaker=None, content_safety=None,
                    cost_guard=cost_guard, user_id="u-1", question="q",
                ):
                    pass

        asyncio.run(collect())
        cost_guard.record_usage.assert_called_once()

    def test_record_stream_usage_estimation(self) -> None:
        """_record_stream_usage 按问题与草稿长度估算并累加（空 guard 不抛异常）。"""
        import unittest.mock as mock

        cost_guard = mock.MagicMock()
        question = "2023年山西暴雨个例有哪些？"
        draft = ["最终答案第一段", "最终答案第二段"]
        _record_stream_usage(cost_guard, "u-1", question, draft)
        cost_guard.record_usage.assert_called_once_with(
            "u-1",
            max(1, len(question) // 2),
            len("".join(draft)) // 2,
        )
        # 无 guard 或空 user_id 时不记账、不抛异常。
        _record_stream_usage(None, "", "q", ["a"])
        _record_stream_usage(cost_guard, "", "q", ["a"])


if __name__ == "__main__":
    unittest.main()
