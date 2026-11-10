"""三存储初始化集成测试。

默认跳过；需要本机 compose 服务已启动时设置 RUN_STORAGE_INTEGRATION=1。
"""

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings
from app.domain.taxonomy import (
    AREA_ALIASES,
    DISASTER_FAMILY,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
)
from app.storage.initializer import initialize_storage
from app.storage.milvus.client import build_milvus_client
from app.storage.milvus.collections import list_collections
from app.storage.minio.buckets import list_buckets
from app.storage.postgres.schema import list_columns, list_tables


@unittest.skipUnless(
    os.getenv("RUN_STORAGE_INTEGRATION") == "1",
    "设置 RUN_STORAGE_INTEGRATION=1 后运行三存储集成测试",
)
class TestStorageInitialization(unittest.TestCase):
    """初始化应创建 PostgreSQL 表、Milvus collection 与对象存储 bucket。"""

    def test_initialize_storage_is_idempotent(self):
        """连续初始化两次都不报错，且核心资源存在。"""
        settings = Settings.from_env()

        first = initialize_storage(settings)
        second = initialize_storage(settings)

        self.assertEqual(first["postgres"]["status"], "ok")
        self.assertEqual(second["postgres"]["status"], "ok")
        seed = second["postgres"]["seed"]
        self.assertEqual(seed["disaster_types"], len(STANDARD_DISASTER_TYPES))
        self.assertEqual(
            seed["disaster_family"],
            sum(len(members) for members in DISASTER_FAMILY.values()),
        )
        self.assertEqual(seed["metric_definitions"], len(METRIC_DEFINITIONS))
        self.assertEqual(
            seed["regions"],
            len(SHANXI_CITIES) + 1 + len(set(AREA_ALIASES.values())),
        )
        self.assertEqual(
            seed["region_aliases"],
            len(SHANXI_CITIES) + len(PROVINCE_ALIASES) + len(AREA_ALIASES),
        )

        tables = set(list_tables(settings))
        self.assertIn("case_record", tables)
        self.assertIn("text_chunk", tables)
        self.assertIn("image_metadata", tables)
        self.assertIn("image_disaster", tables)
        self.assertIn("metric_review", tables)
        self.assertIn("title", set(list_columns(settings, "text_chunk")))

        collections = set(list_collections(settings))
        self.assertIn("case_embedding", collections)
        self.assertIn("chunk_embedding", collections)
        client = build_milvus_client(settings)
        try:
            chunk_schema = client.describe_collection("chunk_embedding")
            fields = {field["name"] for field in chunk_schema["fields"]}
            functions = {function["name"] for function in chunk_schema["functions"]}
        finally:
            client.close()
        self.assertTrue({"title", "text", "dense_vector", "sparse_vector"} <= fields)
        self.assertIn("text_bm25", functions)

        buckets = set(list_buckets(settings))
        self.assertIn("case-images", buckets)
        self.assertIn("case-snapshots", buckets)
        self.assertIn("build-artifacts", buckets)


if __name__ == "__main__":
    unittest.main()
