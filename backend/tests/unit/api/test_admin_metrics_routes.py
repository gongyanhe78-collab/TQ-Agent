"""管理员指标摘要接口单元测试：权限、Prometheus 响应解析、成功与降级路径（管理员后台 §5.1）。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_services
from app.api.routes.admin_metrics import (
    _count_active_alerts,
    _query_prometheus,
    router as admin_metrics_router,
)
from app.core.config import Settings


class _FakeAuthService:
    """返回固定用户的假认证服务，供 AdminUserDep 依赖链使用。"""

    def __init__(self, user: dict) -> None:
        self._user = user

    def get_current_user(self, token: str) -> dict:
        """按令牌返回预设用户。"""
        return self._user


def _build_client(user: dict | None = None) -> TestClient:
    """构造带 admin_metrics 路由与假容器的测试客户端。

    参数说明：
        user: 预设当前用户；None 表示不提供 auth_service（无令牌场景）。
    返回：
        TestClient。
    """
    settings = Settings.from_env()
    services = SimpleNamespace(
        settings=settings,
        auth_service=_FakeAuthService(user) if user is not None else None,
    )
    app = FastAPI()
    app.include_router(admin_metrics_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app)


def _auth_headers() -> dict[str, str]:
    """携带 Bearer 令牌的请求头（角色类用例使用）。"""
    return {"Authorization": "Bearer fake-token"}


def _prom_response(value_text: str) -> str:
    """构造 Prometheus 即时查询成功响应 JSON（单样本 vector）。"""
    return json.dumps({
        "status": "success",
        "data": {"resultType": "vector", "result": [{"metric": {}, "value": [123.4, value_text]}]},
    })


class _FakeResponse:
    """模拟 urllib urlopen 返回对象（支持上下文管理器，配合 with urlopen(...)）。"""

    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def __enter__(self) -> "_FakeResponse":
        """进入上下文管理器。"""
        return self

    def __exit__(self, *args: object) -> bool:
        """退出上下文管理器。"""
        return False

    def read(self) -> bytes:
        """返回响应体字节。"""
        return self._body


class QueryPrometheusTest(unittest.TestCase):
    """Prometheus 即时查询解析与降级。"""

    def test_parses_vector_value(self) -> None:
        """success + vector 单样本 → 返回数值。"""
        with patch("urllib.request.urlopen", return_value=_FakeResponse(_prom_response("2.5"))):
            self.assertEqual(_query_prometheus("http://prometheus:9090", "up"), (2.5, True))

    def test_http_error_returns_none(self) -> None:
        """urlopen 抛异常（监控不可用）→ (None, False) 降级。"""
        with patch("urllib.request.urlopen", side_effect=OSError("conn refused")):
            self.assertEqual(_query_prometheus("http://prometheus:9090", "up"), (None, False))

    def test_empty_result_returns_none(self) -> None:
        """查询成功但无样本（无序列）→ 字段 null 但不降级。"""
        body = json.dumps({"status": "success", "data": {"result": []}})
        with patch("urllib.request.urlopen", return_value=_FakeResponse(body)):
            self.assertEqual(_query_prometheus("http://prometheus:9090", "up"), (None, True))

    def test_non_success_status_returns_none(self) -> None:
        """Prometheus 返回 error 状态 → (None, False) 降级。"""
        body = json.dumps({"status": "error", "errorType": "bad_data"})
        with patch("urllib.request.urlopen", return_value=_FakeResponse(body)):
            self.assertEqual(_query_prometheus("http://prometheus:9090", "up"), (None, False))


class CountAlertsTest(unittest.TestCase):
    """Alertmanager 活动告警计数。"""

    def test_counts_active_alerts(self) -> None:
        """返回告警数组长度。"""
        body = json.dumps([{"name": "a"}, {"name": "b"}])
        with patch("urllib.request.urlopen", return_value=_FakeResponse(body)):
            self.assertEqual(_count_active_alerts("http://alertmanager:9093"), 2)

    def test_failure_returns_none(self) -> None:
        """请求失败 → None（降级）。"""
        with patch("urllib.request.urlopen", side_effect=OSError("down")):
            self.assertIsNone(_count_active_alerts("http://alertmanager:9093"))


class SummaryRouteTest(unittest.TestCase):
    """/api/admin/metrics/summary 权限与数据组装。"""

    def test_requires_login(self) -> None:
        """无令牌 → 401。"""
        client = _build_client()
        response = client.get("/api/admin/metrics/summary")
        self.assertEqual(response.status_code, 401)

    def test_requires_admin_role(self) -> None:
        """普通用户 → 403。"""
        client = _build_client({"user_id": "u1", "role": "user", "status": "active"})
        response = client.get("/api/admin/metrics/summary", headers=_auth_headers())
        self.assertEqual(response.status_code, 403)

    def test_summary_success(self) -> None:
        """管理员 + 监控正常 → 200，字段齐全且 degraded=false。"""
        client = _build_client({"user_id": "u1", "role": "admin", "status": "active"})
        with (
            patch("app.api.routes.admin_metrics._query_prometheus", side_effect=lambda *_: (1.5, True)),
            patch("app.api.routes.admin_metrics._count_active_alerts", return_value=2),
        ):
            response = client.get("/api/admin/metrics/summary", headers=_auth_headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        items = body["items"]
        for key in ("qps", "error_5xx_rate", "p95", "p99", "tokens_24h", "memory_hit_rate"):
            self.assertEqual(items[key], 1.5)
        self.assertEqual(items["active_alerts"], 2)
        self.assertFalse(body["degraded"])
        self.assertIn("updated_at", body)

    def test_summary_degraded(self) -> None:
        """监控不可用 → 全部字段 null，degraded=true，仍返回 200。"""
        client = _build_client({"user_id": "u1", "role": "admin", "status": "active"})
        with (
            patch("app.api.routes.admin_metrics._query_prometheus", return_value=(None, False)),
            patch("app.api.routes.admin_metrics._count_active_alerts", return_value=None),
        ):
            response = client.get("/api/admin/metrics/summary", headers=_auth_headers())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["degraded"])
        self.assertIsNone(body["items"]["qps"])
        self.assertIsNone(body["items"]["active_alerts"])


if __name__ == "__main__":
    unittest.main()