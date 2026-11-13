"""对象存储预签名 URL 测试。"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings
from app.storage.minio.objects import presigned_get_url


class _FakeObjectClient:
    """记录预签名参数并返回固定 URL。"""

    def __init__(self):
        self.call = None

    def presigned_get_object(self, bucket, object_key, expires):
        self.call = (bucket, object_key, expires)
        return "https://files.example.com/signed"


class TestPresignedUrl(unittest.TestCase):
    """浏览器 URL 应使用公开端点而不是内部容器地址。"""

    def test_uses_public_endpoint_and_expiry(self):
        """配置的公开端点、bucket、对象键和有效期都应生效。"""
        env = {
            "MINIO_ENDPOINT": "seaweedfs:9000",
            "MINIO_PUBLIC_ENDPOINT": "files.example.com",
            "MINIO_PUBLIC_SECURE": "true",
            "MINIO_PRESIGN_EXPIRY_SECONDS": "600",
        }
        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(dotenv_path=None)
        client = _FakeObjectClient()

        with patch("app.storage.minio.objects.build_object_client", return_value=client) as builder:
            url = presigned_get_url(settings, "case-images", "case-1/rain.png")

        self.assertEqual(url, "https://files.example.com/signed")
        self.assertEqual(client.call[0], "case-images")
        self.assertEqual(client.call[2].total_seconds(), 600)
        builder.assert_called_once_with(
            settings,
            endpoint="files.example.com",
            secure=True,
        )


if __name__ == "__main__":
    unittest.main()