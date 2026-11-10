"""图片类型人工抽检优先级测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.image_review import image_type_review_priority


class TestImageReviewPriority(unittest.TestCase):
    """明确图件高置信，模式/预报类图件需重点人工复核。"""

    def test_specific_image_is_high_confidence(self):
        """累计降水图可直接按关键词判定。"""
        self.assertEqual(
            image_type_review_priority("图1 累计降水量分布"),
            "high",
        )

    def test_forecast_verification_is_low_confidence(self):
        """模式/TS/准确率图需要人工复核。"""
        self.assertEqual(
            image_type_review_priority("图2 模式预报TS评分"),
            "low",
        )

    def test_generic_circulation_is_medium_confidence(self):
        """泛化环流形势图列为中等置信。"""
        self.assertEqual(
            image_type_review_priority("图3 500hPa环流形势"),
            "medium",
        )
