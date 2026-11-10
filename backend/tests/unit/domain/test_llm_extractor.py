"""LLM 指标抽取器单元测试（仅测无需网络的纯函数）。"""

import sys
import unittest
from datetime import date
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

    def test_wind_county_threshold_normalization(self):
        """6/7 级大风县市数应归一到通用阈值计数。"""
        content = (
            '{"metrics": [{"metric_code": "wind_county_ge_5", '
            '"threshold": 6, "stat_count": 103}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].metric_code, "wind_speed_ge_threshold_count")
        self.assertEqual(metrics[0].threshold, 6.0)
        self.assertEqual(metrics[0].stat_count, 103)

    def test_temp_drop_24h_without_context_normalizes_to_process_max(self):
        """没有 24h/较前一日上下文时，归为过程最大降温。"""
        content = (
            '{"metrics": [{"metric_code": "temp_drop_24h_max", '
            '"value": 16, "source_text": "27日最低气温下降幅度最大超16℃"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "temp_drop_max")

    def test_temp_drop_24h_with_context_stays(self):
        """明确写“较前一日”时保留 24h 最大降温。"""
        content = (
            '{"metrics": [{"metric_code": "temp_drop_24h_max", '
            '"value": 15.4, "source_text": "最低气温较前一日下降15.4℃"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "temp_drop_24h_max")

    def test_station_max_wind_normalizes_to_max_speed(self):
        """源文“最大站点风速”应归为最大风速，而不是极大风速。"""
        content = (
            '{"metrics": [{"metric_code": "wind_gust_max_speed", '
            '"value": 18.4, "source_text": "最大五台山中台18.4m/s"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "wind_max_speed")

    def test_max_value_expression_stays_gust(self):
        """“最大值出现在某站”保留极大风速语义。"""
        content = (
            '{"metrics": [{"metric_code": "wind_gust_max_speed", '
            '"value": 34.5, "source_text": "最大值出现在娄烦林钟山,达到34.5m/s"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "wind_gust_max_speed")

    def test_max_appears_at_station_stays_gust(self):
        """“最大出现在某站”仍是极大风速，不能归为最大风速。"""
        content = (
            '{"metrics": [{"metric_code": "wind_gust_max_speed", '
            '"value": 30.7, "source_text": "最大出现在岚县上明30.7m/s"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "wind_gust_max_speed")

    def test_llm_max_speed_with_appears_at_station_normalizes_to_gust(self):
        """LLM 若把“最大出现在某站”写成最大风速，应归回极大风速。"""
        content = (
            '{"metrics": [{"metric_code": "wind_max_speed", '
            '"value": 30.7, "source_text": "最大出现在岚县上明30.7m/s"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "wind_gust_max_speed")

    def test_scale_only_gust_normalizes_to_scale_metric(self):
        """“极大风6-8级”应归为极大风速等级。"""
        content = (
            '{"metrics": [{"metric_code": "wind_gust_max_speed", '
            '"scale": "6-8级", "source_text": "极大风6-8级"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(metrics[0].metric_code, "wind_gust_max_scale")

    def test_scale_only_wind_count_is_not_scale_metric(self):
        """“103县市出现6级以上大风”不能变成极大风速等级。"""
        content = (
            '{"metrics": [{"metric_code": "wind_gust_max_speed", '
            '"scale": "6级", "source_text": "103县市出现6级以上大风天气"}]}'
        )
        metrics = parse_llm_response(content)

        self.assertEqual(merge_metrics([], metrics), [])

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

    def test_merge_range_and_value_duplicate(self):
        """规则区间与 LLM 同区间应合并，并补全地点。"""
        rule = [
            CaseMetricValue(
                metric_code="precipitation_total_range",
                value=3.2,
                min_value=0.1,
                max_value=3.2,
            )
        ]
        llm = [
            CaseMetricValue(
                metric_code="precipitation_total_range",
                min_value=0.1,
                max_value=3.2,
                location="大同、朔州、忻州",
            )
        ]

        merged = merge_metrics(rule, llm)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].location, "大同、朔州、忻州")

    def test_merge_rejects_scale_only_wind_gust(self):
        """6级/7级大风统计不能作为极大风速值。"""
        llm = [
            CaseMetricValue(
                metric_code="wind_gust_max_speed",
                scale="6 级",
                source_text="103县市出现6级以上大风天气",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])

    def test_merge_rejects_wind_count_without_wind(self):
        """降温县数不能误映射为大风阈值计数。"""
        llm = [
            CaseMetricValue(
                metric_code="wind_speed_ge_threshold_count",
                stat_count=117,
                source_text="全省共117个县（市、区）均出现降温",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])

    def test_merge_rejects_wind_count_when_caption_mentions_wind(self):
        """图注含“极大风速实况”但正文是降温时，仍不能算大风站数。"""
        llm = [
            CaseMetricValue(
                metric_code="wind_speed_ge_threshold_count",
                stat_count=117,
                source_text="图15（f）极大风速实况；全省共117个县均出现降温",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])

    def test_merge_rejects_upper_bound_as_temp_min(self):
        """温度区间的高值不能作为最低气温。"""
        llm = [
            CaseMetricValue(
                metric_code="temp_min",
                value=-2.7,
                source_text="最低气温介于-25.6℃（新荣）～-2.7℃（永济）之间",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])

    def test_merge_rejects_snow_intensity_as_rain_intensity(self):
        """小时最大雪强不能映射为小时最大雨强。"""
        llm = [
            CaseMetricValue(
                metric_code="hourly_max_rain_intensity",
                value=3.0,
                source_text="小时最大雪强在芮城，达3mm/h",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])

    def test_merge_same_count_fills_date(self):
        """同 code 同计数的规则与 LLM 条目应合并并补日期。"""
        rule = [
            CaseMetricValue(
                metric_code="temp_below_0_count",
                stat_count=117,
                source_text="最低气温在0℃以下",
            )
        ]
        llm = [
            CaseMetricValue(
                metric_code="temp_below_0_count",
                stat_count=117,
                occurred_on=date(2025, 1, 11),
                source_text="最低气温在0℃以下",
            )
        ]

        merged = merge_metrics(rule, llm)

        self.assertEqual(len(merged), 1)
        self.assertEqual(str(merged[0].occurred_on), "2025-01-11")

    def test_merge_equivalent_wind_count_codes(self):
        """两个等价的大风阈值计数 code 应合并为一条。"""
        rule = [
            CaseMetricValue(
                metric_code="wind_speed_ge_threshold_count",
                threshold=5.0,
                stat_count=116,
                source_text="全省共116县市出现5级以上大风天气",
            )
        ]
        llm = [
            CaseMetricValue(
                metric_code="wind_county_ge_5",
                threshold=5.0,
                stat_count=116,
                source_text="全省共116县市出现5级以上大风天气",
            )
        ]
        self.assertEqual(len(merge_metrics(rule, llm)), 1)

    def test_expand_wind_level_ranges(self):
        """风速条目中的等级区间应展开为极大风速等级指标。"""
        metric = CaseMetricValue(
            metric_code="wind_gust_max_speed",
            value=25.7,
            location="五台山",
            source_text="极大风6-8级，山区9-10级，最大五台山25.7m/s",
        )
        merged = merge_metrics([], [metric])
        scales = sorted(
            item.scale for item in merged if item.metric_code == "wind_gust_max_scale"
        )
        self.assertEqual(scales, ["6-8 级", "9-10 级"])

    def test_drop_numeric_level_without_speed_unit(self):
        """没有 m/s 的“极大风6-8级”不能作为风速值。"""
        metric = CaseMetricValue(
            metric_code="wind_gust_max_speed",
            value=8.0,
            source_text="极大风6-8级",
        )
        merged = merge_metrics([], [metric])
        self.assertEqual(
            [item.metric_code for item in merged],
            ["wind_gust_max_scale"],
        )

    def test_merge_keeps_different_wind_thresholds(self):
        """站数相同但阈值不同的两条大风统计不能合并。"""
        rule = [
            CaseMetricValue(
                metric_code="wind_speed_ge_threshold_count",
                threshold=5.0,
                stat_count=100,
                source_text="5级以上大风100站",
            )
        ]
        llm = [
            CaseMetricValue(
                metric_code="wind_county_ge_5",
                threshold=6.0,
                stat_count=100,
                source_text="6级以上大风100站",
            )
        ]
        self.assertEqual(len(merge_metrics(rule, llm)), 2)

    def test_merge_rejects_drop_threshold_as_range(self):
        """“降温大于等于12℃有7站”不能伪造成过程降温幅度范围。"""
        llm = [
            CaseMetricValue(
                metric_code="temp_drop_total_range",
                value=12.0,
                source_text="降温幅度大于等于12℃有7 站",
            )
        ]
        self.assertEqual(merge_metrics([], llm), [])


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
