"""管理员动态配置接口测试（阶段8）：admin 保护、PUT/DELETE、规则校验与审计。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_services
from app.api.routes.admin_configs import router as admin_configs_router
from app.core.config import Settings
from app.db.base import Base
from app.db.config_repository import ConfigRepository
from app.services.config_service import ConfigService


class _FakeAuthService:
    """返回固定用户的假认证服务，供 AdminUserDep 依赖链使用。"""

    def __init__(self, user: dict | None) -> None:
        self._user = user

    def get_current_user(self, token: str) -> dict:
        """按令牌返回预设用户；未登录用户抛 InvalidCredentials（路由转 401）。"""
        if self._user is None:
            from app.services.auth_service import InvalidCredentials
            raise InvalidCredentials("未登录")
        return self._user


class _FakeAuditRepository:
    """记录写入的假审计仓储。"""

    def __init__(self) -> None:
        self.records: list[dict] = []

    def add(self, **kwargs: object) -> None:
        """记录一次审计写入。"""
        self.records.append(dict(kwargs))


def _build_client(user: dict | None = None) -> tuple[TestClient, _FakeAuditRepository]:
    """构造带 admin_configs 路由与假容器的测试客户端。

    参数说明：
        user: 预设当前用户；None 表示不提供 auth_service（无令牌场景）。
    返回：
        (TestClient, 审计仓储)。
    """
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    settings = Settings.from_env()
    audit_repo = _FakeAuditRepository()
    services = SimpleNamespace(
        settings=settings,
        auth_service=_FakeAuthService(user),
        config_service=ConfigService(
            ConfigRepository(engine),
            settings=settings,
            enabled=True,
        ),
        audit_repository=audit_repo,
    )
    app = FastAPI()
    app.include_router(admin_configs_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app), audit_repo


def _auth_headers() -> dict[str, str]:
    """携带 Bearer 令牌的请求头。"""
    return {"Authorization": "Bearer fake-token"}


_ADMIN = {
    "user_id": "admin-1",
    "username": "admin_demo",
    "role": "admin",
    "status": "active",
}
_USER = {
    "user_id": "user-1",
    "username": "normal",
    "role": "user",
    "status": "active",
}


class AdminConfigsRoutesTestCase(unittest.TestCase):
    """管理员配置接口权限与读写测试。"""

    def test_list_requires_admin(self) -> None:
        """普通用户访问 /api/admin/configs 返回 403。"""
        client, _ = _build_client(_USER)
        response = client.get("/api/admin/configs", headers=_auth_headers())
        self.assertEqual(response.status_code, 403)

    def test_list_requires_login(self) -> None:
        """无令牌访问返回 401。"""
        client, _ = _build_client(None)
        response = client.get("/api/admin/configs", headers=_auth_headers())
        self.assertEqual(response.status_code, 401)

    def test_put_and_list(self) -> None:
        """admin 可写入配置并列出（含解析结果）。"""
        client, audit = _build_client(_ADMIN)
        rule = {
            "default_value": "qwen3.7-flash",
            "variants": [{"value": "qwen3.8-flash", "weight": 0.1}],
        }
        put = client.put(
            "/api/admin/configs/dashscope_chat_model",
            headers=_auth_headers(),
            json={"rule": rule},
        )
        self.assertEqual(put.status_code, 200)
        self.assertEqual(put.json()["config"]["version"], 1)
        listed = client.get("/api/admin/configs", headers=_auth_headers()).json()
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["key"], "dashscope_chat_model")
        self.assertEqual(listed["items"][0]["resolved"]["source"], "dynamic")
        # 写审计
        self.assertTrue(any(rec.get("action") == "update_config" for rec in audit.records))

    def test_put_invalid_rule_returns_422(self) -> None:
        """非法规则（权重超界）返回 422 且不写审计。"""
        client, audit = _build_client(_ADMIN)
        response = client.put(
            "/api/admin/configs/dashscope_chat_model",
            headers=_auth_headers(),
            json={"rule": {"variants": [{"value": "x", "weight": 2.0}]}},
        )
        self.assertEqual(response.status_code, 422)
        self.assertFalse(any(rec.get("action") == "update_config" for rec in audit.records))

    def test_delete_rollback(self) -> None:
        """删除配置（一键回退）返回 ok 并写审计；再删返回 404。"""
        client, audit = _build_client(_ADMIN)
        client.put(
            "/api/admin/configs/dashscope_chat_model",
            headers=_auth_headers(),
            json={"rule": {"default_value": "old", "variants": [{"value": "new", "weight": 1.0}]}},
        )
        deleted = client.delete(
            "/api/admin/configs/dashscope_chat_model", headers=_auth_headers()
        )
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["ok"], True)
        self.assertTrue(any(rec.get("action") == "delete_config" for rec in audit.records))
        missing = client.delete(
            "/api/admin/configs/dashscope_chat_model", headers=_auth_headers()
        )
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()