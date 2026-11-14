"""数据适配层：PG 行转换、chunk 缓存、预警过滤与健康检查。"""
from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.infrastructure.data_store import PgMilvusDataStore
from app.core.config import Settings

from .fakes import FakeDataStore
from .fixtures import build_cases, build_chunks


class TestDataStore(unittest.TestCase):
    """PgMilvusDataStore 与 FakeDataStore。"""

    def test_pg_row_to_case_conversion(self) -> None:
        """PG 装载行转换为内部 case 形状（灾种/区域/日期范围/来源 key）。"""
        row = {
            "case_id": "abc-1",
            "case_code": "2025-07-abc",
            "title": "2025年7月2-3日暴雨过程",
            "start_date": date(2025, 7, 2),
            "end_date": date(2025, 7, 3),
            "disasters": [{"name": "暴雨", "is_primary": True}],
            "regions": ["运城", "临汾"],
            "warnings": [],
            "metrics": [],
            "summary": "摘要",
        }
        case = PgMilvusDataStore._pg_row_to_case(row)
        self.assertEqual(case["case_id"], "abc-1")
        self.assertEqual(case["disaster_types"], ["暴雨"])
        self.assertEqual(case["affected_areas"], ["运城", "临汾"])
        self.assertEqual(case["date_range"], "2025年7月2日-3日")
        self.assertEqual(case["source_pdf"], "2025")

    def test_fake_store_search_caches_chunks(self) -> None:
        """search_case_chunks 按候选 case_ids 召回并缓存 chunk 内容。"""
        store = FakeDataStore(build_cases(), build_chunks())
        chunks = store.search_case_chunks("暴雨 晋南", [0.1, 0.2], ["c01", "c02"], top_k=10)
        self.assertTrue(chunks)
        self.assertEqual(store.last_search_case_ids, ["c01", "c02"])
        cached = store.get_chunk(chunks[0]["chunk_id"])
        self.assertIsNotNone(cached)
        self.assertIn("content", cached)

    def test_prior_warnings_filter(self) -> None:
        """get_prior_warnings 只保留早于过程开始日期的预警。"""
        case = {
            "case_id": "c01",
            "warnings": [
                {"issue_date": "2025-07-01", "warning_type": "暴雨预警", "level": "蓝",
                 "content": "过程前预警"},
                {"issue_date": "2025-07-03", "warning_type": "暴雨预警", "level": "黄",
                 "content": "过程后预警"},
            ],
        }
        store = FakeDataStore([case])
        records = store.get_prior_warnings(case, date(2025, 7, 2))
        self.assertEqual(len(records), 1)
        self.assertIn("过程前预警", records[0]["text"])

    def test_health_reports_count(self) -> None:
        """health 返回 PG 个例数、Milvus 与 Embedding 状态。"""
        store = FakeDataStore(build_cases(), build_chunks())
        health = store.health()
        self.assertEqual(health["pg_case_count"], 20)
        self.assertTrue(health["milvus_configured"])
        self.assertTrue(health["embedding_available"])


if __name__ == "__main__":
    unittest.main()