"""LLM 指标抽取器单元测试（仅测无需网络的纯函数）。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain import CaseMetricValue, extract_metrics
from app.domain.llm_extractor import merge_metrics, parse_llm_response


class TestParseLlmResponse(unittest.TestCase):
    """LLM 返回 JSON 解析测试。"""

    def test_parse_basic(self):
        """基础 JSON 解析：极大风速 + 地点。"""
        content = '{"metrics": [{"metric_code": "wind_gust_max_speed", "value": 34.5, "location": "娄烦林钟山", "source_text": "达到34.5m/s"}]}'
        metrics = parse_llm_response(content)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].metric_code, "wind_gust_max_speed")
        self.assertEqual(metrics[0].value, 34.5)
        self.assertEqual(metrics[0].location, "娄烦林钟山")

    def test_parse_markdown_fence(self):
        """带 markdown 围栏的返回也能解析。"""
        content = '```json\n{"metrics": [{"metric_code": "temp_min", "value": -25.6}]}\n```'
        metrics = parse_llm_response(content)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].value, -25.6)

    def test_count_reposition(self):
        """计数类指标误放 value 时自动归位到 stat_count。"""
        content = '{"metrics": [{"metric_code": "rainstorm_station_count", "value": 45}]}'
        metrics = parse_llm_response(content)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].stat_count, 45)
        self.assertIsNone(metrics[0].value)

    def test_unknown_code_filtered(self):
        """未知 metric_code 被过滤。"""
        content = '{"metrics": [{"metric_code": "not_exist", "value": 1}]}'
        self.assertEqual(parse_llm_response(content), [])

    def test_invalid_json(self):
        """非法 JSON 抛异常（由调用方兜底）。"""
        with self.assertRaises(Exception):
            parse_llm_response("not json")


class TestMergeMetrics(unittest.TestCase):
    """规则与 LLM 结果合并测试。"""

    def test_merge_dedup(self):
        """同键（指标+数值+地点）去重，规则在前。"""
        rule = [CaseMetricValue(metric_code="temp_min", value=-25.6)]
        llm = [
            CaseMetricValue(metric_code="temp_min", value=-25.6),
            CaseMetricValue(metric_code="temp_min", value=-30.4),
        ]
        merged = merge_metrics(rule, llm)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].value, -25.6)

    def test_merge_rule_priority(self):
        """LLM 同值条目补充规则缺失的地点，不新增重复。"""
        rule = [CaseMetricValue(metric_code="wind_gust_max_speed", value=17.0)]
        llm = [CaseMetricValue(metric_code="wind_gust_max_speed", value=17.0, location="天镇")]
        merged = merge_metrics(rule, llm)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].location, "天镇")


class TestRuleLevelStats(unittest.TestCase):
    """规则层多级等级统计去重修复测试（去重键含 threshold/count）。"""

    def test_multi_level_stats(self):
        """5 条不同阈值的等级统计不应被去重合并。"""
        text = (
            "风力超过12级以上的有4站；风力在11级及以上的有20站；"
            "风力在10级及以上的有70站；风力在9级及以上的有187站；"
            "风力在8级及以上的有391站。"
        )
        metrics = extract_metrics(text)
        stats = [m for m in metrics if m.metric_code == "wind_speed_ge_threshold_count"]
        self.assertEqual(len(stats), 5)
        thresholds = sorted(m.threshold for m in stats)
        self.assertEqual(thresholds, [8.0, 9.0, 10.0, 11.0, 12.0])
        counts = sorted(m.stat_count for m in stats)
        self.assertEqual(counts, [4, 20, 70, 187, 391])


if __name__ == "__main__":
    unittest.main()
