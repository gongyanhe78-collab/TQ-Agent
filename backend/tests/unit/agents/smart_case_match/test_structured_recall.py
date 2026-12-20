"""structured_recall：区域/灾种/时间三维结构化召回与准入门槛。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.matching.normalize import normalize_query
from app.agents.smart_case_match.matching.scoring import structured_recall

from .fixtures import build_cases


class TestStructuredRecall(unittest.TestCase):
    """三维打分与候选截断。"""

    def _recall(self, request: dict) -> list[dict]:
        """便捷入口：normalize 后做结构化召回。"""
        cases = build_cases()
        return structured_recall(normalize_query(request), cases)

    def test_rainstorm_query_ranks_rainstorm_cases(self) -> None:
        """暴雨查询时，暴雨个例排在最前且通过灾种准入。"""
        scored = self._recall({"disaster_types": ["暴雨"], "affected_areas": ["晋南"]})
        self.assertTrue(scored)
        top = scored[0]
        self.assertIn("暴雨", top["disaster_types"])
        self.assertGreaterEqual(top["structured_score"], scored[-1]["structured_score"])
        self.assertTrue(top["disaster_gate_passed"])

    def test_area_score_jinnan(self) -> None:
        """晋南查询时，晋南个例的区域分高于晋北个例。"""
        scored = self._recall({"disaster_types": ["暴雨"], "affected_areas": ["晋南"]})
        by_id = {str(item["case_id"]): item for item in scored}
        self.assertGreater(
            by_id["c01"]["score_breakdown"]["area"],
            by_id["c02"]["score_breakdown"]["area"],
        )

    def test_temporal_score_july(self) -> None:
        """7 月查询时，7 月个例的季节分高于 1 月个例。"""
        scored = self._recall({"disaster_types": ["暴雨"], "date": "2025年7月"})
        by_id = {str(item["case_id"]): item for item in scored}
        self.assertGreater(
            by_id["c01"]["score_breakdown"]["temporal"],
            by_id["c16"]["score_breakdown"]["temporal"],
        )

    def test_composite_disaster_recall(self) -> None:
        """复合灾种（暴雨+大风）查询同时召回两类个例。"""
        scored = self._recall({"disaster_types": ["暴雨", "大风"]})
        ids = [str(item["case_id"]) for item in scored]
        self.assertTrue(any(item in ids for item in ("c01", "c02", "c14", "c17")))
        self.assertTrue(any(item in ids for item in ("c12", "c19")))

    def test_no_conditions_zero_score(self) -> None:
        """一个条件都不给时结构化分为 0，完全交给语义排序。"""
        scored = self._recall({"raw_query": "看看最近有没有类似过程"})
        self.assertTrue(all(item["structured_score"] == 0.0 for item in scored))

    def test_disaster_gate_penalizes_unrelated(self) -> None:
        """查询灾种与个例完全无关时，准入未通过且分数被压降。"""
        scored = self._recall({"disaster_types": ["高温"]})
        by_id = {str(item["case_id"]): item for item in scored}
        heat = by_id["c07"]
        cold = by_id["c16"]
        self.assertTrue(heat["disaster_gate_passed"])
        self.assertFalse(cold["disaster_gate_passed"])
        self.assertGreater(heat["structured_score"], cold["structured_score"])


if __name__ == "__main__":
    unittest.main()
