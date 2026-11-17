"""Prometheus 风格运行指标测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.observability.metrics import (
    record_budget_termination,
    record_model_call,
    record_request,
    record_route,
    render_metrics,
    reset_metrics,
)


class MetricsRegistryTest(unittest.TestCase):
    """指标文本应包含固定标签的请求、路由和模型指标。"""

    def setUp(self) -> None:
        """每个测试前清空进程指标。"""
        reset_metrics()

    def test_render_contains_bounded_metrics(self) -> None:
        """请求、路由、模型与预算指标均应出现在输出中。"""
        record_request("POST", "/api/query/stream", 200, 1.25)
        record_route("structured_cases")
        record_model_call("chat", input_tokens=100, output_tokens=20)
        record_budget_termination("timeout")

        text = render_metrics()

        self.assertIn("app_requests_total", text)
        self.assertIn('route="query_stream"', text)
        self.assertIn("app_request_duration_seconds_bucket", text)
        self.assertIn("app_agent_routes_total", text)
        self.assertIn('route="structured_cases"', text)
        self.assertIn("app_model_calls_total", text)
        self.assertIn("app_model_tokens_total", text)
        self.assertIn("app_budget_terminations_total", text)

    def test_unknown_labels_are_collapsed(self) -> None:
        """任意路径/方法不得形成无界标签。"""
        record_request("TRACE", "/random/path/123", 999, 0.1)
        text = render_metrics()
        self.assertIn('method="OTHER"', text)
        self.assertIn('route="other"', text)
        self.assertIn('status="unknown"', text)


if __name__ == "__main__":
    unittest.main()
