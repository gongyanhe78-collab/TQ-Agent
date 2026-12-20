"""Prometheus 风格运行指标测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.observability.metrics import (
    record_answer_duration,
    record_budget_termination,
    record_circuit_open,
    record_content_blocked,
    record_cost_threshold,
    record_cost_quota_reject,
    record_memory_hit,
    record_model_duration,
    record_model_call,
    record_model_status,
    record_rate_limit_reject,
    record_model_variant,
    record_request,
    record_route,
    record_sse_disconnect,
    record_sse_stream,
    record_stage_duration,
    record_tool_call,
    record_ttft,
    record_usage_drop,
    record_usage_written,
    render_metrics,
    reset_metrics,
    set_gauge,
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

    def test_stage3_security_metrics_rendered(self) -> None:
        """阶段3新增：记忆命中/限流/配额/熔断指标应出现在输出中。"""
        record_memory_hit(True)
        record_memory_hit(False)
        record_rate_limit_reject("per_minute")
        record_cost_quota_reject("daily_token")
        record_circuit_open("dashscope")

        text = render_metrics()

        self.assertIn("app_memory_hits_total", text)
        self.assertIn('result="hit"', text)
        self.assertIn('result="miss"', text)
        self.assertIn("app_rate_limit_rejects_total", text)
        self.assertIn('reason="per_minute"', text)
        self.assertIn("app_cost_quota_rejects_total", text)
        self.assertIn('reason="daily_token"', text)
        self.assertIn("app_circuit_open_total", text)
        self.assertIn('name="dashscope"', text)

    def test_content_blocked_rendered(self) -> None:
        """阶段6新增：内容安全拦截指标应出现在输出中。"""
        record_content_blocked("input")
        record_content_blocked("output")
        text = render_metrics()
        self.assertIn("app_content_blocked_total", text)
        self.assertIn('stage="input"', text)
        self.assertIn('stage="output"', text)

    def test_t08_cost_metrics_rendered(self) -> None:
        """T08：用量写入/丢弃/来源/阈值指标应出现在输出中。"""
        record_usage_written(3)
        record_usage_drop("capacity")
        record_cost_threshold(80, "warn")
        text = render_metrics()
        self.assertIn("app_usage_events_written_total", text)
        self.assertIn("app_usage_events_dropped_total", text)
        self.assertIn('reason="capacity"', text)
        self.assertIn("app_cost_quota_threshold_total", text)
        self.assertIn('threshold="80"', text)
        self.assertIn('action="warn"', text)

    def test_t09_model_and_tool_metrics_rendered(self) -> None:
        """T09：模型状态/耗时、工具调用、阶段耗时指标应出现在输出中。"""
        record_model_status("chat", "qwen-plus", "success")
        record_model_status("chat", "qwen-plus", "error")
        record_model_duration("chat", "qwen-plus", 1.2)
        record_tool_call("pg_find_cases", "success", 0.5)
        record_stage_duration("retrieval", 0.3)
        text = render_metrics()
        self.assertIn("app_model_call_status_total", text)
        self.assertIn('status="success"', text)
        self.assertIn('model="qwen_plus"', text)
        self.assertIn("app_model_call_duration_seconds_bucket", text)
        self.assertIn("app_tool_call_duration_seconds_bucket", text)
        self.assertIn("app_stage_duration_seconds_bucket", text)
        # 不同直方图桶边界应与写入时保持一致（T08 修复点）。
        self.assertIn('le="0.1"', text)
        self.assertIn('le="0.5"', text)

    def test_t09_sse_and_ttft_metrics_rendered(self) -> None:
        """T09：SSE 流结果、断连与 TTFT 指标应出现在输出中。"""
        record_ttft(1.5)
        record_answer_duration(True, "success", 8.0)
        record_sse_stream("success")
        record_sse_disconnect()
        text = render_metrics()
        self.assertIn("app_time_to_first_token_seconds_bucket", text)
        self.assertIn("app_answer_duration_seconds_bucket", text)
        self.assertIn("app_sse_streams_total", text)
        self.assertIn('outcome="disconnect"', text)
        self.assertIn('outcome="success"', text)

    def test_gauges_rendered(self) -> None:
        """通用 gauge 指标应渲染出当前瞬时值。"""
        set_gauge("app_work_queue_depth", (("queue", "supervisor"),), 3)
        text = render_metrics()
        self.assertIn("app_work_queue_depth", text)
        self.assertIn('queue="supervisor"} 3.0', text)


if __name__ == "__main__":
    unittest.main()


class AbRouteMetricsTest(unittest.TestCase):
    """阶段7 A/B 分流指标应保留 ab_A/ab_B 标签（不被归一到 other）。"""

    def setUp(self) -> None:
        """每个测试前清空进程指标。"""
        reset_metrics()

    def test_ab_routes_kept_as_labels(self) -> None:
        """record_route("ab_A"/"ab_B") 应原样出现在指标文本中。"""
        record_route("ab_A")
        record_route("ab_B")
        text = render_metrics()
        self.assertIn('route="ab_A"', text)
        self.assertIn('route="ab_B"', text)
        self.assertNotIn('route="ab_A"\napp_agent_routes_total{route="other"}', text)

    def test_supervisor_model_kind_kept(self) -> None:
        """record_model_variant("supervisor", ...) 应保留 kind=supervisor。"""
        record_model_variant("supervisor", "qwen3.8-flash")
        text = render_metrics()
        self.assertIn('kind="supervisor"', text)
