"""运行期检索编排测试。"""

import os
import sys
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.core.config import Settings
from app.services.query.models import CaseEvidence, ChunkEvidence, QueryFilters
from app.services.query.retrieval import QueryRetrievalService


def _case_row(case_id="case-1", case_code="FST2025-7-001"):
    """构造与 PostgreSQL 查询结果结构一致的个例。"""
    return {
        "case_id": case_id,
        "case_code": case_code,
        "title": "7月23-26日北部暴雨过程",
        "start_date": date(2025, 7, 23),
        "end_date": date(2025, 7, 26),
        "disasters": [{"name": "暴雨", "is_primary": True}],
        "regions": ["晋北"],
        "metrics": [
            {
                "code": "precipitation_total_max",
                "name": "过程最大降水量",
                "unit": "mm",
                "value": 303,
            }
        ],
        "warnings": [],
    }


class _Embedding:
    """固定查询向量客户端。"""

    def embed_query(self, _question):
        return [0.1, 0.2]


class _FailingEmbedding:
    """模拟 Embedding 服务不可用。"""

    def embed_query(self, _question):
        raise RuntimeError("offline")


class _Vector:
    """记录过滤参数并返回固定文本块。"""

    def __init__(self):
        self.case_ids = None

    def search_chunks(self, _question, _embedding, case_ids=None, top_k=10):
        self.case_ids = case_ids
        return [
            ChunkEvidence(
                chunk_id="chunk-1",
                case_id="case-1",
                case_code="FST2025-7-001",
                chunk_type="weather_facts",
                title="7月过程 -> 实况描述",
                text="过程最大降水量303mm。",
                score=0.03,
            )
        ]

    def search_cases(self, *_args, **_kwargs):
        return []


class _SimilarVector(_Vector):
    """返回参照个例向量，并记录相似检索使用的查询向量。"""

    def __init__(self):
        super().__init__()
        self.looked_up_case_id = None
        self.case_search_embedding = None

    def get_case_embedding(self, case_id):
        self.looked_up_case_id = case_id
        return [0.9, 0.8]

    def search_cases(self, embedding, **_kwargs):
        self.case_search_embedding = embedding
        return [
            CaseEvidence(
                case_id="case-2",
                case_code="FST2025-7-002",
                title="7月1-2日暴雨过程",
                start_date=None,
                end_date=None,
                score=0.91,
            )
        ]


class _MultiChunkVector(_Vector):
    """返回多个候选并记录召回数量。"""

    def __init__(self):
        super().__init__()
        self.top_k = None

    def search_chunks(self, _question, _embedding, case_ids=None, top_k=10):
        self.case_ids = case_ids
        self.top_k = top_k
        return [
            ChunkEvidence("chunk-1", "case-1", "FST2025-7-001", "weather_facts", "块1", "内容1", 0.03),
            ChunkEvidence("chunk-2", "case-1", "FST2025-7-001", "circulation", "块2", "内容2", 0.02),
            ChunkEvidence("chunk-3", "case-1", "FST2025-7-001", "forecast", "块3", "内容3", 0.01),
        ]


class _Reranker:
    """记录重排参数并将候选逆序。"""

    def __init__(self, fail=False):
        self.fail = fail
        self.top_n = None

    def is_available(self):
        return True

    def rerank(self, _question, hits, top_n):
        self.top_n = top_n
        if self.fail:
            raise RuntimeError("offline")
        return list(reversed(hits))[:top_n]


class TestQueryRetrievalService(unittest.TestCase):
    """检索链路应正确组合 PG、Milvus 与对象存储。"""

    def setUp(self):
        with patch.dict(os.environ, {}, clear=True):
            self.settings = Settings.from_env(dotenv_path=None)
        self.filters = QueryFilters(disasters=("暴雨",), year=2025)
        self.image_rows = [
            {
                "image_id": "image-1",
                "case_id": "case-1",
                "image_type": "precipitation",
                "minio_bucket": "case-images",
                "minio_object": "case-1/rain.png",
                "caption": "过程累计降水量",
                "disasters": ["暴雨"],
            }
        ]

    def test_structured_route_returns_metrics_and_images(self):
        """统计类问题应直接返回 PostgreSQL 指标和预签名图件。"""
        service = QueryRetrievalService(
            self.settings,
            _Embedding(),
            _Vector(),
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            image_finder=lambda *_args, **_kwargs: self.image_rows,
            url_builder=lambda *_args, **_kwargs: "http://localhost:9000/signed",
        )

        result = service.retrieve("2025年晋北暴雨统计", filters=self.filters)

        self.assertEqual(result.route, "structured_cases")
        self.assertEqual(result.cases[0].metrics[0].value, 303)
        self.assertEqual(result.images[0].url, "http://localhost:9000/signed")

    def test_hybrid_route_passes_pg_whitelist_to_milvus(self):
        """混合检索必须把 PG 命中的 case_id 作为 Milvus 白名单。"""
        vector = _Vector()
        service = QueryRetrievalService(
            self.settings,
            _Embedding(),
            vector,
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            case_loader=lambda *_args, **_kwargs: [_case_row()],
            image_finder=lambda *_args, **_kwargs: [],
        )

        result = service.retrieve("2025年晋北暴雨的实况", filters=self.filters)

        self.assertEqual(result.route, "hybrid")
        self.assertEqual(vector.case_ids, ["case-1"])
        self.assertEqual(result.chunks[0].chunk_id, "chunk-1")
        self.assertEqual(result.cases[0].score, 0.03)

    def test_embedding_failure_degrades_to_structured_cases(self):
        """Embedding 不可用时应保留结构化事实而非报错。"""
        service = QueryRetrievalService(
            self.settings,
            _FailingEmbedding(),
            _Vector(),
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            image_finder=lambda *_args, **_kwargs: [],
        )

        result = service.retrieve("2025年晋北暴雨的实况", filters=self.filters)

        self.assertEqual(result.cases[0].case_id, "case-1")
        self.assertTrue(any("向量服务不可用" in item for item in result.warnings))

    def test_similar_cases_use_reference_case_embedding(self):
        """相似个例应使用参照个例画像向量，而不是问题文本向量。"""
        vector = _SimilarVector()
        service = QueryRetrievalService(
            self.settings,
            _FailingEmbedding(),
            vector,
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            case_loader=lambda *_args, **_kwargs: [
                _case_row("case-2", "FST2025-7-002")
            ],
            image_finder=lambda *_args, **_kwargs: [],
        )

        result = service.retrieve(
            "找几个和2025年7月23-26日晋北暴雨相似的个例",
            filters=self.filters,
        )

        self.assertEqual(vector.looked_up_case_id, "case-1")
        self.assertEqual(vector.case_search_embedding, [0.9, 0.8])
        self.assertEqual(result.cases[0].case_id, "case-2")
        self.assertEqual(result.reference_cases[0].case_id, "case-1")

    def test_hybrid_reranks_wide_candidate_set(self):
        """混合检索应扩大候选集后重排，并按 top_k 截断。"""
        vector = _MultiChunkVector()
        reranker = _Reranker()
        service = QueryRetrievalService(
            self.settings,
            _Embedding(),
            vector,
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            case_loader=lambda *_args, **_kwargs: [_case_row()],
            image_finder=lambda *_args, **_kwargs: [],
            reranker=reranker,
        )

        result = service.retrieve("2025年晋北暴雨的实况", filters=self.filters, top_k=2)

        self.assertEqual(vector.top_k, 30)
        self.assertEqual(reranker.top_n, 2)
        self.assertEqual([item.chunk_id for item in result.chunks], ["chunk-3", "chunk-2"])

    def test_rerank_failure_keeps_rrf_order(self):
        """rerank 异常时应使用原始 RRF 前 top_k，而不是中断回答。"""
        service = QueryRetrievalService(
            self.settings,
            _Embedding(),
            _MultiChunkVector(),
            case_finder=lambda *_args, **_kwargs: [_case_row()],
            case_loader=lambda *_args, **_kwargs: [_case_row()],
            image_finder=lambda *_args, **_kwargs: [],
            reranker=_Reranker(fail=True),
        )

        result = service.retrieve("2025年晋北暴雨的实况", filters=self.filters, top_k=2)

        self.assertEqual([item.chunk_id for item in result.chunks], ["chunk-1", "chunk-2"])
        self.assertTrue(any("rerank" in item.lower() for item in result.warnings))


if __name__ == "__main__":
    unittest.main()
