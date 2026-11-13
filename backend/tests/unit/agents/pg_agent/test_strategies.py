"""PG 子 Agent 策略单元测试：别名补全与反思重写。"""

from __future__ import annotations

import unittest

from app.agents.pg_agent.strategies import (
    apply_rewrite,
    complete_slots,
    pick_rewrite_strategy,
)
from app.services.query.models import MetricFilter, QueryFilters


class TestCompleteSlots(unittest.TestCase):
    """槽位补全：解决“温度最高”匹配不到“最高气温”的核心问题。"""

    def test_metric_alias_mapping(self) -> None:
        """“温度最高”补入 temp_max 指标。"""
        filters, updates = complete_slots(
            "2025年7月28日山西哪个市温度最高",
            QueryFilters(year=2025),
        )
        self.assertIn("temp_max", filters.metric_codes)
        self.assertEqual(updates["metrics_added"], ["temp_max"])
        self.assertTrue(updates["location_question"])

    def test_disaster_alias_mapping(self) -> None:
        """“高温”补入灾种槽位。"""
        filters, _ = complete_slots(
            "2025年7月高温多少度",
            QueryFilters(year=2025),
        )
        self.assertIn("高温", filters.disasters)

    def test_region_alias_mapping(self) -> None:
        """“山西”补入区域槽位。"""
        filters, _ = complete_slots(
            "山西哪个市温度最高",
            QueryFilters(),
        )
        self.assertIn("山西", filters.regions)


class TestRewriteStrategies(unittest.TestCase):
    """反思重写策略菜单。"""

    def test_pick_add_disaster_when_empty(self) -> None:
        """第一轮无命中且问题含灾种词时选择补灾种策略。"""
        strategy = pick_rewrite_strategy(
            "2025年7月高温多少度",
            QueryFilters(year=2025),
            {"cases": []},
        )
        self.assertEqual(strategy, "add_disaster_slot")

    def test_pick_add_metric_when_hit(self) -> None:
        """有命中但缺指标槽位时选择补指标策略。"""
        strategy = pick_rewrite_strategy(
            "2025年7月温度最高多少",
            QueryFilters(year=2025, disasters=("高温",)),
            {"cases": [{"case_id": "c1"}]},
        )
        self.assertEqual(strategy, "add_metric_slot")

    def test_apply_rewrite_add_metric(self) -> None:
        """执行补指标策略后返回带 temp_max 的条件。"""
        rewritten = apply_rewrite(
            "add_metric_slot",
            "2025年7月温度最高多少",
            QueryFilters(year=2025, disasters=("高温",)),
        )
        self.assertIn("temp_max", rewritten.metric_codes)
        self.assertIn("高温", rewritten.disasters)

    def test_apply_rewrite_add_year(self) -> None:
        """执行补年份策略后填入年份。"""
        rewritten = apply_rewrite(
            "add_year",
            "2025年7月高温多少度",
            QueryFilters(),
        )
        self.assertEqual(rewritten.year, 2025)


if __name__ == "__main__":
    unittest.main()
