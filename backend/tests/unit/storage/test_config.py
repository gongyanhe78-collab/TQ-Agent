"""存储层配置读取测试。"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings


class TestSettings(unittest.TestCase):
    """配置应从环境变量读取存储连接信息，且不在导入时连接外部服务。"""

    def test_reads_storage_settings(self):
        """PostgreSQL、Milvus、对象存储配置应完整映射。"""
        env = {
            "POSTGRES_HOST": "db.example.com",
            "POSTGRES_PORT": "6543",
            "POSTGRES_USER": "risk_user",
            "POSTGRES_PASSWORD": "secret",
            "POSTGRES_DB": "risk_db",
            "DATABASE_URL": "postgresql+psycopg://risk_user:secret@db.example.com:6543/risk_db",
            "MILVUS_URI": "http://milvus.example.com:19530",
            "MILVUS_TOKEN": "token",
            "MILVUS_DATABASE": "risk",
            "MILVUS_DENSE_DIM": "1024",
            "MILVUS_DENSE_TOP_K": "20",
            "MILVUS_SPARSE_TOP_K": "40",
            "MILVUS_RRF_K": "80",
            "MINIO_ENDPOINT": "s3.example.com:9000",
            "MINIO_ACCESS_KEY": "access",
            "MINIO_SECRET_KEY": "secret-key",
            "MINIO_SECURE": "true",
            "MINIO_BUCKET_IMAGES": "images",
            "MINIO_BUCKET_SNAPSHOTS": "snapshots",
            "MINIO_BUCKET_ARTIFACTS": "artifacts",
            "DASHSCOPE_API_KEY": "test-key",
            "DASHSCOPE_BASE_URL": "https://example.com/v1",
            "DASHSCOPE_CHAT_MODEL": "chat-model",
            "DASHSCOPE_EMBEDDING_MODEL": "embedding-model",
            "DASHSCOPE_EMBEDDING_BATCH_SIZE": "8",
        }

        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(dotenv_path=None)

        self.assertEqual(settings.postgres_host, "db.example.com")
        self.assertEqual(settings.postgres_port, 6543)
        self.assertEqual(settings.postgres_db, "risk_db")
        self.assertEqual(
            settings.database_url,
            "postgresql+psycopg://risk_user:secret@db.example.com:6543/risk_db",
        )
        self.assertEqual(settings.milvus_uri, "http://milvus.example.com:19530")
        self.assertEqual(settings.milvus_database, "risk")
        self.assertEqual(settings.milvus_dense_dim, 1024)
        self.assertEqual(settings.milvus_dense_top_k, 20)
        self.assertEqual(settings.milvus_sparse_top_k, 40)
        self.assertEqual(settings.milvus_rrf_k, 80)
        self.assertEqual(settings.object_endpoint, "s3.example.com:9000")
        self.assertTrue(settings.object_secure)
        self.assertEqual(settings.object_bucket_images, "images")
        self.assertEqual(settings.object_bucket_snapshots, "snapshots")
        self.assertEqual(settings.object_bucket_artifacts, "artifacts")
        self.assertEqual(settings.dashscope_api_key, "test-key")
        self.assertEqual(settings.dashscope_base_url, "https://example.com/v1")
        self.assertEqual(settings.dashscope_chat_model, "chat-model")
        self.assertEqual(settings.dashscope_embedding_model, "embedding-model")
        self.assertEqual(settings.embedding_batch_size, 8)

    def test_boolean_and_default_values(self):
        """未配置时应使用安全的本地默认值。"""
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env(dotenv_path=None)

        self.assertEqual(settings.postgres_host, "localhost")
        self.assertEqual(settings.postgres_port, 5432)
        self.assertEqual(settings.milvus_uri, "http://localhost:19530")
        self.assertEqual(settings.milvus_dense_dim, 1024)
        self.assertFalse(settings.object_secure)
        self.assertEqual(settings.object_bucket_images, "case-images")


if __name__ == "__main__":
    unittest.main()
