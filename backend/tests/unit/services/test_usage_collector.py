"""T08 请求级用量采集器测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.observability.context import bind_request_context, reset_request_context
from app.services.cost.collector import (
    UsageCollector,
    bind_usage_collector,
    current_usage_collector,
    reset_usage_collector,
)


class UsageCollectorTest(unittest.TestCase):
    """采集器记录、容量与上下文绑定行为。"""

    def test_record_and_drain(self) -> None:
        """record 后 drain 应返回全部事件并清空。"""
        collector = UsageCollector()
        collector.record(
            model="qwen-plus",
            kind="chat",
            input_tokens=100,
            output_tokens=50,
            token_source="provider",
        )
        events = collector.drain()
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.model, "qwen-plus")
        self.assertEqual(event.input_tokens, 100)
        self.assertEqual(event.output_tokens, 50)
        self.assertEqual(event.token_source, "provider")
        self.assertGreater(event.estimated_cost, 0.0)
        self.assertEqual(collector.count(), 0)

    def test_capacity_drops_excess(self) -> None:
        """超过容量的事件应丢弃并计数。"""
        collector = UsageCollector(capacity=2)
        for index in range(5):
            collector.record(
                model="qwen-plus",
                kind="chat",
                input_tokens=index,
                output_tokens=0,
            )
        self.assertEqual(collector.count(), 2)

    def test_record_text_estimate(self) -> None:
        """字符估算应生成 token_source=estimate 的事件。"""
        collector = UsageCollector()
        collector.record_text_estimate(
            model="qwen-plus",
            kind="chat",
            question="今天太原天气如何",
            answer="今天太原晴天。",
        )
        events = collector.drain()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].token_source, "estimate")
        self.assertGreater(events[0].input_tokens, 0)
        self.assertGreater(events[0].output_tokens, 0)

    def test_context_binding(self) -> None:
        """bind_usage_collector 后 current_usage_collector 应返回同一实例。"""
        state_token = bind_request_context("req-u1")
        collector = UsageCollector()
        token = bind_usage_collector(collector)
        try:
            self.assertIs(current_usage_collector(), collector)
            # 请求上下文里的 user_id 应写入事件。
            collector.record(model="m", kind="chat", input_tokens=1, output_tokens=1)
        finally:
            reset_usage_collector(token)
            reset_request_context(state_token)
        self.assertIsNone(current_usage_collector())


if __name__ == "__main__":
    unittest.main()
