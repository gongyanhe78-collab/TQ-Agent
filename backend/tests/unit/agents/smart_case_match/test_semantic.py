"""语义补充与 Rerank：可用性检查、降级路径与融合。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.matching.normalize import normalize_query
from app.agents.smart_case_match.matching.scoring import add_semantic_scores
from app.agents.smart_case_match.matching.semantic_rerank import rerank_semantic_hits

from .fakes import FakeDataStore, FakeEmbeddingClient, FakeRerankClient
from .fixtures import build_cases, build_chunks


class TestSemanticScoring(unittest.TestCase):
    """语义分计算与 Rerank 状态。"""

    def setUp(self) -> None:
        self.cases = build_cases()
        self.chunks = build_chunks()
        self.query = normalize_query({"disaster_types": ["暴雨"], "affected_areas": ["晋南"]})

    def test_semantic_scores_available(self) -> None:
        """Embedding 可用时，候选带上语义分且 semantic_available=True。"""
        store = FakeDataStore(self.cases, self.chunks)
        embedding = FakeEmbeddingClient(available=True)
        candidates = [dict(item) for item in self.cases[:4]]
        updated, warnings = add_semantic_scores(self.query, candidates, store, embedding)
        self.assertEqual(warnings, [])
        self.assertTrue(all(item["semantic_available"] for item in updated))
        self.assertTrue(all(item["semantic_score"] > 0 for item in updated))
        self.assertTrue(all(item["semantic_chunk_ids"] for item in updated))

    def test_embedding_unavailable_neutral(self) -> None:
        """Embedding 不可用时返回中性语义分并给出警告。"""
        store = FakeDataStore(self.cases, self.chunks)
        embedding = FakeEmbeddingClient(available=False)
        candidates = [dict(item) for item in self.cases[:4]]
        updated, warnings = add_semantic_scores(self.query, candidates, store, embedding)
        self.assertTrue(warnings)
        self.assertTrue(all(item["semantic_score"] == 0.0 for item in updated))
        self.assertTrue(all(item["semantic_available"] is False for item in updated))

    def test_rerank_called(self) -> None:
        """Rerank 可用且返回排序时状态为 called，语义分被精排修正。"""
        store = FakeDataStore(self.cases, self.chunks)
        embedding = FakeEmbeddingClient(available=True)
        candidates, _ = add_semantic_scores(self.query, [dict(item) for item in self.cases[:4]], store, embedding)
        rerank = FakeRerankClient(available=True)
        updated, status, warnings = rerank_semantic_hits(self.query, candidates, store, rerank)
        self.assertEqual(status, "called")
        self.assertEqual(warnings, [])
        self.assertTrue(any(item.get("semantic_rerank_available") for item in updated))

    def test_rerank_not_available_warning(self) -> None:
        """Rerank 不可用时保留向量排序并给出警告。"""
        store = FakeDataStore(self.cases, self.chunks)
        embedding = FakeEmbeddingClient(available=True)
        candidates, _ = add_semantic_scores(self.query, [dict(item) for item in self.cases[:4]], store, embedding)
        updated, status, warnings = rerank_semantic_hits(self.query, candidates, store, FakeRerankClient(available=False))
        self.assertEqual(status, "not_available")
        self.assertTrue(warnings)

    def test_rerank_failed_warning(self) -> None:
        """Rerank 调用抛异常时降级保留原排序并给出警告。"""
        store = FakeDataStore(self.cases, self.chunks)
        embedding = FakeEmbeddingClient(available=True)
        candidates, _ = add_semantic_scores(self.query, [dict(item) for item in self.cases[:4]], store, embedding)
        updated, status, warnings = rerank_semantic_hits(self.query, candidates, store, FakeRerankClient(available=True, fail=True))
        self.assertEqual(status, "failed")
        self.assertTrue(warnings)
        self.assertEqual(len(updated), len(candidates))


if __name__ == "__main__":
    unittest.main()
