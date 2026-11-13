"""Milvus 混合检索适配器测试。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.vector.hybrid import MilvusHybridRetriever, normalize_hybrid_hits


class TestHybridHitNormalization(unittest.TestCase):
    """Milvus 不同返回形态应统一成稳定证据对象。"""

    def test_normalizes_entity_and_distance(self):
        """命中字典中的 entity 与 distance 应被展开。"""
        rows = [
            {
                "id": "chunk-1",
                "distance": 0.032,
                "entity": {
                    "chunk_id": "chunk-1",
                    "case_id": "case-1",
                    "case_code": "2025-01-01",
                    "chunk_type": "weather_facts",
                    "title": "1月过程 -> 实况描述",
                    "text": "最大风速 30m/s。",
                    "seq": 1,
                },
            }
        ]

        hits = normalize_hybrid_hits(rows)

        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].chunk_id, "chunk-1")
        self.assertEqual(hits[0].case_id, "case-1")
        self.assertAlmostEqual(hits[0].score, 0.032)


class _CaseVectorClient:
    """按 case_id 返回个例画像向量的 Milvus 测试客户端。"""

    def __init__(self):
        self.filter = None

    def query(self, **kwargs):
        self.filter = kwargs["filter"]
        return [{"case_id": "case-1", "embedding": [0.2, 0.3, 0.4]}]


class TestCaseEmbeddingLookup(unittest.TestCase):
    """相似检索应先读取参照个例的画像向量。"""

    def test_returns_embedding_for_case_id(self):
        """给定 case_id 应返回对应稠密向量并生成过滤表达式。"""
        client = _CaseVectorClient()
        retriever = MilvusHybridRetriever(SimpleNamespace(), client=client)

        vector = retriever.get_case_embedding("case-1")

        self.assertEqual(vector, [0.2, 0.3, 0.4])
        self.assertIn('"case-1"', client.filter)


class _RecordingClient:
    """记录 hybrid_search 调用次数与 close 的 Milvus 测试客户端。"""

    def __init__(self) -> None:
        self.searches = 0
        self.closed = False

    def hybrid_search(self, **kwargs):
        """返回空结果，仅记录调用。"""
        self.searches += 1
        return []

    def close(self) -> None:
        self.closed = True


def _milvus_settings() -> SimpleNamespace:
    """构造 search_chunks 所需的检索参数配置。"""
    return SimpleNamespace(
        milvus_dense_top_k=30,
        milvus_sparse_top_k=30,
        milvus_rrf_k=60,
    )


class TestSharedClient(unittest.TestCase):
    """共享客户端应懒加载、缓存且永不关闭，避免并发检索 closed channel 竞态。"""

    def test_injected_client_is_not_closed_after_search(self) -> None:
        """注入客户端后检索不应触发 close，否则并发调用会共享同一连接被关闭。"""
        client = _RecordingClient()
        retriever = MilvusHybridRetriever(_milvus_settings(), client=client)

        chunks = retriever.search_chunks("测试", [0.0] * 8, top_k=3)

        self.assertEqual(chunks, [])
        self.assertEqual(client.searches, 1)
        self.assertFalse(client.closed)

    def test_lazy_shared_client_is_cached_and_never_closed(self) -> None:
        """未注入客户端时应懒加载一次并缓存，多次检索复用同一客户端。"""
        fake_client = _RecordingClient()
        with patch(
            "app.services.vector.hybrid.build_milvus_client",
            return_value=fake_client,
        ):
            retriever = MilvusHybridRetriever(_milvus_settings())
            retriever.search_chunks("问题一", [0.0] * 8, top_k=2)
            retriever.search_chunks("问题二", [0.0] * 8, top_k=2)

        self.assertEqual(fake_client.searches, 2)
        self.assertFalse(fake_client.closed)


if __name__ == "__main__":
    unittest.main()
