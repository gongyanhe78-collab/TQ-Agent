"""评测 Harness 汇总辅助测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.runners.harness import _summarize
from evals.schemas.dataset import EvaluationCaseResult


class HarnessSummaryTest(unittest.TestCase):
    """汇总应暴露实际 chunk 可评估数量。"""

    def test_evidence_id_scoped_count(self) -> None:
        """只有实际返回 chunk 的结果才进入证据 ID 可评估计数。"""
        results = [
            EvaluationCaseResult(
                case_id="a",
                category="检索",
                question="q",
                expected_chunk_ids=["c1"],
                actual_chunk_ids=["c1"],
            ),
            EvaluationCaseResult(
                case_id="b",
                category="检索",
                question="q",
                expected_chunk_ids=["c2"],
                actual_chunk_ids=[],
            ),
        ]
        summary = _summarize(results)
        self.assertEqual(summary["evidence_id_scoped_count"], 1.0)


if __name__ == "__main__":
    unittest.main()
