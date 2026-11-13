"""运行期检索评测指标测试。"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_retrieval import first_relevant_rank, summarize_ranks  # noqa: E402


class TestRetrievalMetrics(unittest.TestCase):
    """严格 chunk 命中指标应可复算。"""

    def test_first_relevant_rank_uses_one_based_position(self):
        """目标块在第一个位置时 rank 应为 1，缺失时为 None。"""
        self.assertEqual(first_relevant_rank(["a", "b"], {"b"}), 2)
        self.assertIsNone(first_relevant_rank(["a"], {"b"}))

    def test_summarize_ranks_calculates_hit_recall_and_mrr(self):
        """单目标黄金集上 Recall@k 与 Hit@k 应一致。"""
        summary = summarize_ranks([1, 3, None])

        self.assertEqual(summary["hit_at_1"], 0.3333)
        self.assertEqual(summary["hit_at_3"], 0.6667)
        self.assertEqual(summary["hit_at_5"], 0.6667)
        self.assertEqual(summary["recall_at_5"], 0.6667)
        self.assertEqual(summary["mrr_at_5"], 0.4444)


if __name__ == "__main__":
    unittest.main()
