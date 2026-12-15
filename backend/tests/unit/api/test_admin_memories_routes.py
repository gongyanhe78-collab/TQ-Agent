# -*- coding: utf-8 -*-
"""管理员长期记忆画像接口测试：按用户聚合 / 批量软删 / 权限（SQLite + 假容器）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_services
from app.api.routes.admin import router as admin_router
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.repositories.memory_repository import MemoryRepository
from app.services.memory_service import MemoryService


class _FakeAuthService:
    """返回固定用户的假认证服务，供 AdminUserDep 依赖链使用。"""

    def __init__(self, user: dict | None) -> None:
        self._user = user

    def get_current_user(self, token: str) -> dict:
        """按令牌返回预设用户；未登录用户抛 InvalidCredentials。"""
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


_ADMIN = {"user_id": "admin-1", "username": "admin_demo", "role": "admin", "status": "active"}
_USER = {"user_id": "user-1", "username": "normal", "role": "user", "status": "active"}


class AdminMemoriesRoutesTestCase(unittest.TestCase):
    """管理员画像聚合与治理接口。"""

    def setUp(self) -> None:
        """构造 SQLite 引擎、用户、画像数据与测试客户端。"""
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        now = datetime.now(UTC)
        self.alice_id = "u-alice"
        self.bob_id = "u-bob"
        for user_id, username in (("u-alice", "alice"), ("u-bob", "bob")):
            self.auth.create_user(
                user_id=user_id,
                username=username,
                password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
                role="user",
                now=now,
            )
        self.repo = MemoryRepository(self.engine)
        # alice 两条结构化画像 + 一条候选；bob 一条。
        self.repo.upsert_profile_field(
            "u-alice", category="disaster", field_key="关注灾种",
            field_value="暴雨、冰雹", status="active", extraction_mode="llm",
        )
        self.repo.upsert_profile_field(
            "u-alice", category="region", field_key="关注区域",
            field_value="晋北", status="active", extraction_mode="llm",
        )
        self.repo.create(user_id="u-alice", content="候选偏好", status="candidate")
        self.repo.upsert_profile_field(
            "u-bob", category="preference", field_key="回复格式",
            field_value="用表格", status="active", extraction_mode="llm",
        )

    def _client(self, user: dict) -> TestClient:
        """构造带 admin 路由与假容器的测试客户端。"""
        settings = Settings.from_env()
        audit_repo = _FakeAuditRepository()
        memory_service_for = lambda uid: MemoryService(
            repository=MemoryRepository(self.engine),
            vector_store=None,
            redis_client=None,
            embedding_client=None,
        )
        services = SimpleNamespace(
            settings=settings,
            auth_service=_FakeAuthService(user),
            engine=self.engine,
            memory_service_for=memory_service_for,
            audit_repository=audit_repo,
        )
        app = FastAPI()
        app.include_router(admin_router)
        app.dependency_overrides[get_services] = lambda: services
        self.audit_repo = audit_repo
        return TestClient(app)

    def _headers(self) -> dict[str, str]:
        """携带 Bearer 令牌的请求头。"""
        return {"Authorization": "Bearer fake-token"}

    def test_requires_admin(self) -> None:
        """普通用户访问返回 403。"""
        client = self._client(_USER)
        response = client.get("/api/admin/memories", headers=self._headers())
        self.assertEqual(response.status_code, 403)

    def test_aggregates_by_user(self) -> None:
        """GET 按用户聚合：preferences 只含最新值、版本取最大、含条数与用户名。"""
        client = self._client(_ADMIN)
        response = client.get("/api/admin/memories", headers=self._headers())
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total"], 2)
        by_user = {item["user_id"]: item for item in payload["items"]}
        alice = by_user["u-alice"]
        self.assertEqual(alice["username"], "alice")
        self.assertEqual(alice["display_name"], "alice")
        self.assertEqual(alice["preferences"]["关注灾种"], "暴雨、冰雹")
        self.assertEqual(alice["preferences"]["关注区域"], "晋北")
        self.assertEqual(alice["memory_count"], 3)  # 2 结构化 + 1 候选 legacy
        self.assertGreaterEqual(alice["profile_version"], 1)
        bob = by_user["u-bob"]
        self.assertEqual(bob["preferences"]["回复格式"], "用表格")
        self.assertEqual(bob["memory_count"], 1)

    def test_delete_user_memories(self) -> None:
        """DELETE 软删全部画像并写审计；无画像返回 404。"""
        client = self._client(_ADMIN)
        response = client.delete("/api/admin/memories/u-alice", headers=self._headers())
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        # alice 全部置 deleted
        self.assertEqual(self.repo.list_all("u-alice", limit=50), [])
        deleted = [item for item in self.repo.list_all("u-alice", limit=50)] or self.repo.list_active("u-alice", limit=50)
        self.assertEqual(deleted, [])
        # bob 不受影响
        self.assertEqual(len(self.repo.list_all("u-bob", limit=50)), 1)
        # 审计记录
        self.assertTrue(any(r.get("action") == "delete_memory" for r in self.audit_repo.records))
        # 再次删除返回 404
        again = client.delete("/api/admin/memories/u-alice", headers=self._headers())
        self.assertEqual(again.status_code, 404)


if __name__ == "__main__":
    unittest.main()
