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

class HarnessContextSnapshotTest(unittest.TestCase):
    """_snapshot_result 应保存检索上下文文本供 Ragas 评估。"""

    def test_snapshot_keeps_chunk_contexts(self) -> None:
        """chunks 的 title+text 应快照进 contexts 字段。"""
        from evals.runners.harness import _snapshot_result
        from evals.schemas.dataset import GoldenCase

        case = GoldenCase(
            case_id="c1",
            category="检索",
            question="q",
            expected_route="hybrid",
        )
        raw = {
            "route": "hybrid",
            "answer": "答",
            "cases": [],
            "chunks": [
                {"chunk_id": "chunk-1", "title": "标题A", "text": "正文A"},
                {"chunk_id": "chunk-2", "title": "", "text": "正文B"},
                {"chunk_id": "chunk-3", "title": "标题C", "text": ""},
            ],
            "citations": [],
        }
        result = _snapshot_result(case, raw)
        self.assertIn("标题A\n正文A", result.contexts)
        self.assertIn("正文B", result.contexts)
        self.assertIn("标题C", result.contexts)  # text 为空时 title 保留
        self.assertEqual(result.actual_chunk_ids, ["chunk-1", "chunk-2", "chunk-3"])
