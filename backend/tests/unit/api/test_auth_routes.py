"""P1 认证路由单元测试：注册/登录/刷新/登出/me（TestClient + 假容器）。"""

from __future__ import annotations

import sys
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_services
from app.api.routes.auth import router as auth_router
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.security.tokens import AccessTokenService
from app.services.auth_service import AuthService


def _build_app() -> TestClient:
    """构造带认证路由与假容器的测试应用。"""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    settings = Settings.from_env()
    auth_service = AuthService(
        repository=AuthRepository(engine),
        access_tokens=AccessTokenService(
            secret=settings.auth_jwt_secret,
            ttl_seconds=settings.auth_access_ttl_seconds,
        ),
        refresh_ttl=timedelta(days=settings.auth_refresh_ttl_days),
    )
    services = SimpleNamespace(settings=settings, auth_service=auth_service)
    app = FastAPI()
    app.include_router(auth_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app)


class TestAuthRoutes(unittest.TestCase):
    """认证接口闭环。"""

    def setUp(self) -> None:
        """构造测试客户端。"""
        self.client = _build_app()

    def test_register_sets_refresh_cookie(self) -> None:
        """注册返回访问令牌并设置 HttpOnly 刷新 Cookie。"""
        response = self.client.post("/api/auth/register", json={"username": "alice", "password": "abc12345"})
        self.assertEqual(response.status_code, 201)
        body = response.json()
        self.assertIn("access_token", body)
        self.assertEqual(body["user"]["username"], "alice")
        cookie = response.cookies.get("risk_refresh_token")
        self.assertTrue(cookie)

    def test_login_wrong_password(self) -> None:
        """错误密码登录返回 401。"""
        self.client.post("/api/auth/register", json={"username": "alice", "password": "abc12345"})
        response = self.client.post("/api/auth/login", json={"username": "alice", "password": "badpass99"})
        self.assertEqual(response.status_code, 401)

    def test_me_with_bearer(self) -> None:
        """携带访问令牌可读取当前用户。"""
        register = self.client.post("/api/auth/register", json={"username": "alice", "password": "abc12345"})
        access_token = register.json()["access_token"]
        response = self.client.get("/api/auth/me", headers={"Authorization": f"Bearer {access_token}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["user"]["username"], "alice")

    def test_me_without_token_rejected(self) -> None:
        """无令牌访问受保护接口返回 401。"""
        response = self.client.get("/api/auth/me")
        self.assertEqual(response.status_code, 401)

    def test_refresh_roundtrip(self) -> None:
        """用刷新 Cookie 换新访问令牌。"""
        register = self.client.post("/api/auth/register", json={"username": "alice", "password": "abc12345"})
        old_access = register.json()["access_token"]
        refresh_response = self.client.post("/api/auth/refresh")
        self.assertEqual(refresh_response.status_code, 200)
        new_access = refresh_response.json()["access_token"]
        self.assertNotEqual(old_access, new_access)

    def test_logout_clears_cookie(self) -> None:
        """登出后刷新令牌失效并清除 Cookie。"""
        self.client.post("/api/auth/register", json={"username": "alice", "password": "abc12345"})
        logout = self.client.post("/api/auth/logout")
        self.assertEqual(logout.status_code, 200)
        self.assertEqual(logout.cookies.get("risk_refresh_token"), None)
        refresh_response = self.client.post("/api/auth/refresh")
        self.assertEqual(refresh_response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
