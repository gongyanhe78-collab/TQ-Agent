"""指标 HTTP 端点与中间件测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


class MetricsEndpointTest(unittest.TestCase):
    """GET /metrics 应返回 Prometheus 文本且无需登录。"""

    def test_metrics_endpoint_is_public(self) -> None:
        """指标端点应返回 text/plain。"""
        settings = Settings.from_env()
        with patch("app.main.build_container", return_value=object()):
            with TestClient(create_app(settings)) as client:
                response = client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/plain", response.headers["content-type"])
        self.assertIn("app_requests_total", response.text)


if __name__ == "__main__":
    unittest.main()
