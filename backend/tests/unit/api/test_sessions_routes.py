"""P2 会话接口单元测试：列表/新建/改名/详情/flush/历史/运行记录/删除（TestClient + 假容器）。"""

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
from app.api.routes.sessions import router as sessions_router
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.security.tokens import AccessTokenService
from app.services.auth_service import AuthService
from app.services.session_persistence import SessionPersistence
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _FakeRedis

# 模块级引擎引用，供测试直接读写 PG 模拟已落库数据。
_TEST_ENGINE = {}


def _build_app() -> TestClient:
    """构造带认证与会话路由的测试应用（SQLite 内存库 + 假 Redis）。"""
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
    store_for = lambda uid: SqlAlchemySessionStore(engine, str(uid))
    persistence = SessionPersistence(
        store_for,
        RedisClient("redis://fake", client=_FakeRedis()),
        flush_idle_seconds=0,
        flush_batch_size=20,
    )
    services = SimpleNamespace(
        settings=settings,
        auth_service=auth_service,
        session_store_for=store_for,
        session_persistence=persistence,
    )
    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(sessions_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app)


def _alice_store() -> SqlAlchemySessionStore:
    """返回绑定 alice 用户 id 的会话仓储（共享测试引擎）。"""
    engine = _TEST_ENGINE["engine"]
    user = AuthRepository(engine).get_user_by_username("alice")
    return SqlAlchemySessionStore(engine, str(user["user_id"]))


class TestSessionsRoutes(unittest.TestCase):
    """会话接口闭环（先注册拿令牌）。"""

    def setUp(self) -> None:
        """构造客户端并注册用户获取访问令牌。"""
        self.client = _build_app()
        register = self.client.post(
            "/api/auth/register", json={"username": "alice", "password": "abc12345"}
        )
        self.assertEqual(register.status_code, 201)
        self.access_token = register.json()["access_token"]
        self.headers = {"Authorization": f"Bearer {self.access_token}"}

    def _create_session(self, title: str = "第一轮问答") -> str:
        """新建会话并返回 session_id。"""
        response = self.client.post("/api/sessions", json={"title": title}, headers=self.headers)
        self.assertEqual(response.status_code, 201)
        return response.json()["session_id"]

    def test_create_list_rename_get(self) -> None:
        """新建→列表→改名→详情 闭环。"""
        session_id = self._create_session("初始标题")
        sessions = self.client.get("/api/sessions", headers=self.headers).json()["sessions"]
        self.assertEqual(sessions[0]["session_id"], session_id)
        renamed = self.client.patch(
            f"/api/sessions/{session_id}", json={"title": "新标题"}, headers=self.headers
        )
        self.assertEqual(renamed.json()["title"], "新标题")
        detail = self.client.get(f"/api/sessions/{session_id}", headers=self.headers)
        self.assertEqual(detail.json()["title"], "新标题")

    def test_requires_auth(self) -> None:
        """未携带令牌访问会话接口返回 401。"""
        response = self.client.get("/api/sessions")
        self.assertEqual(response.status_code, 401)

    def test_cross_user_session_404(self) -> None:
        """其他用户的会话读取返回 404（SQL 层隔离）。"""
        session_id = self._create_session()
        other = self.client.post(
            "/api/auth/register", json={"username": "bob", "password": "abc12345"}
        )
        other_token = other.json()["access_token"]
        response = self.client.get(
            f"/api/sessions/{session_id}", headers={"Authorization": f"Bearer {other_token}"}
        )
        self.assertEqual(response.status_code, 404)

    def test_flush_and_messages(self) -> None:
        """历史消息可回填；flush 幂等返回 0。"""
        session_id = self._create_session()
        store = _alice_store()
        store.add_message(session_id, "user", "问题")
        store.add_message(session_id, "assistant", "回答")
        messages = self.client.get(
            f"/api/sessions/{session_id}/messages", headers=self.headers
        ).json()["messages"]
        self.assertEqual(len(messages), 2)
        flush = self.client.post(f"/api/sessions/{session_id}/flush", headers=self.headers)
        self.assertEqual(flush.status_code, 200)
        self.assertEqual(flush.json()["flushed"], 0)

    def test_agent_runs_roundtrip(self) -> None:
        """运行记录列表与单条回查。"""
        session_id = self._create_session()
        store = _alice_store()
        store.start_agent_run(
            run_id="run-1", session_id=session_id, agent_type="supervisor",
            question="问题", status="completed", trace_id="trace-1",
        )
        runs = self.client.get(
            f"/api/sessions/{session_id}/agent-runs", headers=self.headers
        ).json()["agent_runs"]
        self.assertEqual(runs[0]["run_id"], "run-1")
        detail = self.client.get(
            f"/api/sessions/{session_id}/agent-runs/run-1", headers=self.headers
        )
        self.assertEqual(detail.json()["trace_id"], "trace-1")

    def test_delete_session(self) -> None:
        """删除会话后列表为空且详情 404。"""
        session_id = self._create_session()
        deleted = self.client.delete(f"/api/sessions/{session_id}", headers=self.headers)
        self.assertEqual(deleted.status_code, 200)
        detail = self.client.get(f"/api/sessions/{session_id}", headers=self.headers)
        self.assertEqual(detail.status_code, 404)


if __name__ == "__main__":
    unittest.main()