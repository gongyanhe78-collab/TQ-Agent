"""selection：质量门槛、固定 top3、多样性控制与 LLM 平局微调。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.matching.selection import (
    apply_llm_tie_break,
    select_cases,
)


def _candidate(case_id: str, structured: float, source: str = "2025") -> dict:
    """构造一个带结构化分与来源的候选。"""
    return {
        "case_id": case_id,
        "title": f"过程{case_id}",
        "structured_score": structured,
        "retrieval_score": structured,
        "source_pdf": source,
        "score_breakdown": {"disaster": 0.9, "area": 0.6, "temporal": 0.5},
    }


class TestSelection(unittest.TestCase):
    """选择逻辑。"""

    def test_select_top3_sorted(self) -> None:
        """固定取前 3 且按原排序恢复顺序、带 rank。"""
        ranked = [_candidate("a", 0.9), _candidate("b", 0.8), _candidate("c", 0.7),
                  _candidate("d", 0.6)]
        selected, warnings = select_cases(ranked, 3, "moderate")
        self.assertEqual([item["case_id"] for item in selected], ["a", "b", "c"])
        self.assertEqual([item["rank"] for item in selected], [1, 2, 3])
        self.assertEqual(warnings, [])

    def test_diversity_limits_same_source(self) -> None:
        """同一来源（同年）的个例在 moderate 模式下最多入选 2 个。"""
        ranked = [
            _candidate("a1", 0.9, source="2025"),
            _candidate("a2", 0.85, source="2025"),
            _candidate("a3", 0.8, source="2025"),
            _candidate("b1", 0.7, source="2024"),
        ]
        selected, _ = select_cases(ranked, 3, "moderate")
        ids = [item["case_id"] for item in selected]
        self.assertEqual(len(ids), 3)
        self.assertIn("b1", ids)  # 第三名必须是不同来源
        self.assertLessEqual(sum(1 for item in ids if item.startswith("a")), 2)

    def test_insufficient_qualified_warning(self) -> None:
        """合格个例不足 3 个时返回实际数量并给出警告。"""
        ranked = [_candidate("a", 0.9), _candidate("b", 0.8)]
        selected, warnings = select_cases(ranked, 3, "moderate")
        self.assertEqual(len(selected), 2)
        self.assertTrue(any("仅找到" in item for item in warnings))

    def test_quality_gate_excludes_low(self) -> None:
        """结构化分低于 0.30 的候选被质量门槛排除。"""
        ranked = [_candidate("a", 0.9), _candidate("b", 0.2), _candidate("c", 0.1)]
        selected, _ = select_cases(ranked, 3, "moderate")
        ids = [item["case_id"] for item in selected]
        self.assertEqual(ids, ["a"])
        self.assertNotIn("b", ids)

    def test_llm_tie_break_applies_penalty(self) -> None:
        """LLM 动态兼容度只允许降权，不允许抬高弱机制候选。"""
        ranked = [_candidate("a", 0.9), _candidate("b", 0.88)]
        assessment = {
            "a": {
                "dimension_scores": {"hazard_match": 0.9, "mechanism": 0.1},
                "missing_dimensions": ["intensity"],
                "metric_scores": {},
                "assessment_source": "llm",
            },
        }
        adjusted = apply_llm_tie_break(
            ranked, ["a", "b"], assessment,
            {"penalty_floor": 0.55, "penalty_span": 0.45, "dimensions": [
                {"key": "hazard_match", "weight": 0.4, "required": True},
                {"key": "mechanism", "weight": 0.2, "required": False},
            ]},
        )
        by_id = {item["case_id"]: item for item in adjusted}
        # b 没有评估 → 使用 penalty_floor 降权；a 有评估 → 按兼容度降权。
        self.assertLess(by_id["b"]["retrieval_score"], 0.9)
        self.assertIn("llm_compatibility", by_id["a"]["score_breakdown"])


if __name__ == "__main__":
    unittest.main()