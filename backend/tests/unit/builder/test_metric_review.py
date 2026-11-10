"""指标人工复核判定测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.metric_review import review_reason
from app.domain import CaseMetricValue


class TestMetricReviewReason(unittest.TestCase):
    """语义边界指标应生成复核原因，普通指标不应误报。"""

    def test_missing_wind_threshold(self):
        """大风站数缺少阈值时需要复核。"""
        metric = CaseMetricValue(
            metric_code="wind_speed_ge_threshold_count",
            stat_count=4,
            source_text="共4站出现大风天气",
        )
        self.assertEqual(review_reason(metric, [metric]), "缺少明确风力阈值")

    def test_scale_range(self):
        """等级区间需要确认上下限。"""
        metric = CaseMetricValue(
            metric_code="wind_gust_max_scale",
            scale="6-8级",
            source_text="极大风6-8级",
        )
        self.assertEqual(review_reason(metric, [metric]), "等级区间需确认")

    def test_multiple_precipitation_max(self):
        """同一过程多个最大降水量需要确认统计范围。"""
        first = CaseMetricValue(
            metric_code="precipitation_total_max",
            value=303.0,
            source_text="最大303mm",
        )
        second = CaseMetricValue(
            metric_code="precipitation_total_max",
            value=205.5,
            source_text="国家站最大205.5mm",
        )
        self.assertEqual(
            review_reason(first, [first, second]),
            "同一过程存在多个最大值，需确认统计范围",
        )

    def test_normal_metric_no_review(self):
        """普通降水范围指标不需要复核。"""
        metric = CaseMetricValue(
            metric_code="precipitation_total_range",
            min_value=0.1,
            max_value=50.7,
            source_text="降水量0.1～50.7mm",
        )
        self.assertIsNone(review_reason(metric, [metric]))
