# -*- coding: utf-8 -*-
"""P4 记忆接口单元测试：列表/确认激活/修改/删除（TestClient + 假容器 + SQLite）。"""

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
from app.api.routes.memories import router as memories_router
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.repositories.memory_repository import MemoryRepository
from app.security.tokens import AccessTokenService
from app.services.auth_service import AuthService
from app.services.memory_service import MemoryService
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _FakeRedis

_TEST_ENGINE = {}


def _build_app() -> TestClient:
    """构造带认证与记忆路由的测试应用（SQLite 内存库 + 假 Redis）。"""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _TEST_ENGINE["engine"] = engine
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
    fake_redis = _FakeRedis()
    memory_service_for = lambda uid: MemoryService(
        repository=MemoryRepository(engine),
        vector_store=None,
        redis_client=RedisClient("redis://fake", client=fake_redis),
        embedding_client=None,
    )
    store_for = lambda uid: SqlAlchemySessionStore(engine, str(uid))
    services = SimpleNamespace(
        settings=settings,
        auth_service=auth_service,
        session_store_for=store_for,
        memory_service_for=memory_service_for,
        profile_extract_tasks_for=_FakeExtractTasks.for_self,
    )
    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(memories_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app)


def _register(client: TestClient, username: str) -> dict:
    """注册并返回登录响应。"""
    return client.post(
        "/api/auth/register",
        json={"username": username, "password": "Passw0rd!123"},
    ).json()


def _auth_headers(client: TestClient, username: str) -> dict:
    """登录并返回 Authorization 头。"""
    login = client.post(
        "/api/auth/login",
        json={"username": username, "password": "Passw0rd!123"},
    ).json()
    return {"Authorization": f"Bearer {login['access_token']}"}

class _FakeExtractTasks:
    """记录调度调用的假画像提取任务服务（进程级单例实例）。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    @classmethod
    def for_self(cls, uid: str | None = None) -> "_FakeExtractTasks":
        """返回共享单例实例（记录跨测试的调用）。"""
        if not hasattr(cls, "_singleton"):
            cls._singleton = cls()
        return cls._singleton

    def schedule(self, user_id: str, session_id: str) -> dict:
        """记录调度并返回 scheduled。"""
        self.calls.append((str(user_id), str(session_id)))
        return {"ok": True, "status": "scheduled"}


class TestMemoriesRoutes(unittest.TestCase):
    """记忆列表 / 确认激活 / 修改 / 删除 / 跨用户隔离。"""

    @classmethod
    def setUpClass(cls) -> None:
        """构造共享测试应用。"""
        cls.client = _build_app()
        _register(cls.client, "alice")
        _register(cls.client, "bob")
        cls.alice_headers = _auth_headers(cls.client, "alice")
        cls.bob_headers = _auth_headers(cls.client, "bob")
        cls.engine = _TEST_ENGINE["engine"]
        cls.repo = MemoryRepository(cls.engine)
        cls.alice_id = str(AuthRepository(cls.engine).get_user_by_username("alice")["user_id"])
        cls.bob_id = str(AuthRepository(cls.engine).get_user_by_username("bob")["user_id"])

    def setUp(self) -> None:
        """每例清空记忆表，避免用例间相互污染。"""
        from app.db.models import MemoryItem
        from sqlalchemy import delete

        with self.engine.begin() as conn:
            conn.execute(delete(MemoryItem))

    def _create(self, user_id: str, content: str, status: str = "active") -> dict:
        """直接经仓储创建一条记忆（模拟已落库数据）。"""
        return self.repo.create(
            user_id=user_id,
            content=content,
            status=status,
        )

    def test_list_memories(self) -> None:
        """GET /api/memories 返回当前用户 active + candidate。"""
        self._create(self.alice_id, "以后重点关注暴雨", status="active")
        self._create(self.alice_id, "以后关注大风", status="candidate")
        response = self.client.get("/api/memories", headers=self.alice_headers)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["memories"]), 2)
        self.assertEqual({item["status"] for item in payload["memories"]}, {"active", "candidate"})

    def test_activate_candidate(self) -> None:
        """PATCH status=active 把候选确认激活。"""
        memory = self._create(self.alice_id, "以后关注大风", status="candidate")
        response = self.client.patch(
            f"/api/memories/{memory['memory_id']}",
            json={"status": "active"},
            headers=self.alice_headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "active")
        fetched = self.repo.get(self.alice_id, memory["memory_id"])
        self.assertEqual(fetched["status"], "active")

    def test_update_content(self) -> None:
        """PATCH 修改正文与类型。"""
        memory = self._create(self.alice_id, "以后关注大风", status="active")
        response = self.client.patch(
            f"/api/memories/{memory['memory_id']}",
            json={"content": "以后重点关注大风", "memory_type": "preference"},
            headers=self.alice_headers,
        )
        self.assertEqual(response.status_code, 200)
        updated = response.json()["memory"]
        self.assertEqual(updated["content"], "以后重点关注大风")
        self.assertEqual(updated["memory_type"], "preference")

    def test_delete_memory(self) -> None:
        """DELETE 软删除当前用户记忆。"""
        memory = self._create(self.alice_id, "以后重点关注暴雨", status="active")
        response = self.client.delete(
            f"/api/memories/{memory['memory_id']}",
            headers=self.alice_headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "deleted")
        fetched = self.repo.get(self.alice_id, memory["memory_id"])
        self.assertEqual(fetched["status"], "deleted")
        self.assertIsNotNone(fetched["deleted_at"])

    def test_cross_user_404(self) -> None:
        """跨用户访问返回 404：bob 无法操作 alice 的记忆。"""
        memory = self._create(self.alice_id, "alice偏好", status="candidate")
        response = self.client.patch(
            f"/api/memories/{memory['memory_id']}",
            json={"status": "active"},
            headers=self.bob_headers,
        )
        self.assertEqual(response.status_code, 404)
        delete_response = self.client.delete(
            f"/api/memories/{memory['memory_id']}",
            headers=self.bob_headers,
        )
        self.assertEqual(delete_response.status_code, 404)

    def test_missing_memory_404(self) -> None:
        """不存在的记忆返回 404。"""
        response = self.client.delete(
            "/api/memories/memory-does-not-exist",
            headers=self.alice_headers,
        )
        self.assertEqual(response.status_code, 404)



class TestExtractSessionRoute(unittest.TestCase):
    """POST /api/memories/extract-session：调度/权限/会话校验。"""

    def setUp(self) -> None:
        """清空调度记录。"""
        _FakeExtractTasks.for_self().calls = []

    def test_extract_session_schedules(self) -> None:
        """当前用户会话可调度提取。"""
        client = _build_app()
        _register(client, "carol")
        headers = _auth_headers(client, "carol")
        user_id = str(AuthRepository(_TEST_ENGINE["engine"]).get_user_by_username("carol")["user_id"])
        store = SqlAlchemySessionStore(_TEST_ENGINE["engine"], user_id)
        session = store.create_session(title="画像会话")
        response = client.post(
            "/api/memories/extract-session",
            json={"session_id": session["session_id"]},
            headers=headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(response.json()["status"], "scheduled")
        self.assertIn((user_id, session["session_id"]), _FakeExtractTasks.for_self().calls)

    def test_extract_session_404_for_other_user(self) -> None:
        """其他用户的会话返回 404。"""
        client = _build_app()
        _register(client, "dave")
        _register(client, "erin")
        dave_headers = _auth_headers(client, "dave")
        dave_id = str(AuthRepository(_TEST_ENGINE["engine"]).get_user_by_username("dave")["user_id"])
        store = SqlAlchemySessionStore(_TEST_ENGINE["engine"], dave_id)
        session = store.create_session(title="dave 会话")
        erin_headers = _auth_headers(client, "erin")
        response = client.post(
            "/api/memories/extract-session",
            json={"session_id": session["session_id"]},
            headers=erin_headers,
        )
        self.assertEqual(response.status_code, 404)

    def test_extract_session_requires_auth(self) -> None:
        """未登录返回 401。"""
        client = _build_app()
        response = client.post(
            "/api/memories/extract-session", json={"session_id": "s-any"}
        )
        self.assertEqual(response.status_code, 401)


if __name__ == "__main__":
    unittest.main()
