"""P1 消息级操作接口单元测试：反馈 / 问题上报 / 共享快照（TestClient + 假容器 + SQLite）。"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_services
from app.api.routes.auth import router as auth_router
from app.api.routes.sessions import (
    reports_router,
    router as sessions_router,
    share_router,
)
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.security.tokens import AccessTokenService
from app.services.auth_service import AuthService
from app.services.session_persistence import SessionPersistence
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _FakeRedis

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
    _TEST_ENGINE["report_dir"] = tempfile.mkdtemp(prefix="report-tests-")
    settings = dataclasses.replace(settings, report_output_dir=Path(_TEST_ENGINE["report_dir"]))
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
    app.include_router(reports_router)
    app.include_router(share_router)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app)


class TestMessageActionsRoutes(unittest.TestCase):
    """消息级操作接口闭环。"""

    def setUp(self) -> None:
        """构造客户端并注册用户，准备一条助手消息。"""
        self.client = _build_app()
        register = self.client.post(
            "/api/auth/register", json={"username": "alice", "password": "abc12345"}
        )
        self.assertEqual(register.status_code, 201)
        self.access_token = register.json()["access_token"]
        self.headers = {"Authorization": f"Bearer {self.access_token}"}
        session = self.client.post("/api/sessions", json={"title": "操作测试"}, headers=self.headers)
        self.session_id = session.json()["session_id"]
        store = _alice_store()
        store.add_message(self.session_id, "user", "2025年1月山西有几次灾害？")
        assistant = store.add_message(self.session_id, "assistant", "2025年1月共发生 3 次灾害。")
        self.message_id = assistant["message_id"]

    def _feedback_url(self) -> str:
        """返回反馈接口地址。"""
        return f"/api/sessions/{self.session_id}/messages/{self.message_id}/feedback"

    def test_requires_auth(self) -> None:
        """未携带令牌访问消息操作接口返回 401。"""
        response = self.client.post(self._feedback_url(), json={"client_id": "web-1", "rating": "love"})
        self.assertEqual(response.status_code, 401)

    def test_feedback_lifecycle(self) -> None:
        """点赞→需要改进→取消 全程闭环，列表回填反馈状态。"""
        love = self.client.post(
            self._feedback_url(), json={"client_id": "web-1", "rating": "love"}, headers=self.headers
        )
        self.assertEqual(love.status_code, 200)
        self.assertEqual(love.json()["rating"], "love")

        improve = self.client.post(
            self._feedback_url(),
            json={"client_id": "web-1", "rating": "needs_improvement", "reason": "遗漏关键信息"},
            headers=self.headers,
        )
        self.assertEqual(improve.json()["rating"], "needs_improvement")

        messages = self.client.get(
            f"/api/sessions/{self.session_id}/messages?client_id=web-1", headers=self.headers
        ).json()["messages"]
        assistant = next(item for item in messages if item["role"] == "assistant")
        self.assertEqual(assistant["feedback"], "needs_improvement")
        self.assertEqual(assistant["feedback_reason"], "遗漏关键信息")

        cancel = self.client.post(
            self._feedback_url(), json={"client_id": "web-1", "rating": "none"}, headers=self.headers
        )
        self.assertEqual(cancel.json()["rating"], "none")

    def test_feedback_on_user_message_rejected(self) -> None:
        """仅助手消息支持反馈，用户消息返回 400。"""
        store = _alice_store()
        user_message = store.add_message(self.session_id, "user", "另一个问题")
        response = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{user_message['message_id']}/feedback",
            json={"client_id": "web-1", "rating": "love"},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 400)

    def test_report_issue(self) -> None:
        """问题上报返回报告编号。"""
        response = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/report",
            json={"client_id": "web-1", "category": "fact_error", "description": "日期写错了"},
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["report_id"].startswith("issue_"))
        self.assertEqual(data["status"], "submitted")

    def test_share_and_revoke(self) -> None:
        """创建共享快照后可撤销，撤销后不可再撤销。"""
        share = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/share",
            headers=self.headers,
        )
        self.assertEqual(share.status_code, 200)
        data = share.json()
        self.assertTrue(data["token"])
        self.assertTrue(data["share_url"].startswith("/share/"))

        revoke = self.client.delete(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/share",
            headers=self.headers,
        )
        self.assertEqual(revoke.status_code, 200)
        self.assertTrue(revoke.json()["revoked"])

        again = self.client.delete(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/share",
            headers=self.headers,
        )
        self.assertEqual(again.status_code, 404)

    def test_cross_user_404(self) -> None:
        """其他用户不能对非本人会话消息执行操作。"""
        other = self.client.post(
            "/api/auth/register", json={"username": "bob", "password": "abc12345"}
        )
        other_token = other.json()["access_token"]
        response = self.client.post(
            self._feedback_url(),
            json={"client_id": "web-1", "rating": "love"},
            headers={"Authorization": f"Bearer {other_token}"},
        )
        self.assertEqual(response.status_code, 404)


def _alice_store() -> SqlAlchemySessionStore:
    """返回绑定 alice 用户 id 的会话仓储（共享测试引擎）。"""
    engine = _TEST_ENGINE["engine"]
    user = AuthRepository(engine).get_user_by_username("alice")
    return SqlAlchemySessionStore(engine, str(user["user_id"]))


class TestExportPdfRoutes(TestMessageActionsRoutes):
    """导出 PDF 闭环：生成报告、下载文件、非法文件名拒绝。"""

    def test_export_and_download_pdf(self) -> None:
        """导出返回报告元数据，下载接口返回 PDF 内容。"""
        export = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/export-pdf",
            headers=self.headers,
        )
        self.assertEqual(export.status_code, 200)
        data = export.json()
        self.assertTrue(data["report_id"].startswith("message_report_"))
        self.assertTrue(data["filename"].endswith(".pdf"))
        self.assertTrue(data["url"].startswith("/api/reports/"))

        download = self.client.get(data["url"], headers=self.headers)
        self.assertEqual(download.status_code, 200)
        self.assertEqual(download.headers["content-type"], "application/pdf")
        self.assertTrue(download.content.startswith(b"%PDF-"))

        # 报告元数据已回写消息 metadata。
        messages = self.client.get(
            f"/api/sessions/{self.session_id}/messages", headers=self.headers
        ).json()["messages"]
        assistant = next(item for item in messages if item["role"] == "assistant")
        reports = assistant.get("metadata", {}).get("reports", [])
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["report_id"], data["report_id"])

    def test_export_empty_answer_rejected(self) -> None:
        """空回答导出返回 400。"""
        store = _alice_store()
        empty = store.add_message(self.session_id, "assistant", "   ")
        response = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{empty['message_id']}/export-pdf",
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 400)

    def test_report_file_name_guard(self) -> None:
        """非法文件名返回 400，防止目录穿越。"""
        response = self.client.get(
            "/api/reports/..%2F..%2Fetc%2Fpasswd.pdf",
            headers=self.headers,
        )
        self.assertIn(response.status_code, (400, 404))


class TestSharePageRoutes(TestMessageActionsRoutes):
    """公开共享页：匿名 JSON 与只读 HTML，防 XSS。"""

    def _create_share(self) -> str:
        """创建共享快照并返回 token。"""
        response = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/share",
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200)
        return response.json()["token"]

    def test_public_json_snapshot(self) -> None:
        """未登录可读共享 JSON，且不含会话元数据。"""
        token = self._create_share()
        response = self.client.get(f"/api/shared-messages/{token}")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("question", data)
        self.assertIn("answer", data)
        self.assertNotIn("session_id", data)
        self.assertNotIn("metadata", data)

    def test_public_html_page_escapes_content(self) -> None:
        """分享页返回 HTML，且用户文本被转义（防 XSS）。"""
        token = self._create_share()
        response = self.client.get(f"/share/{token}")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        body = response.text
        self.assertIn("2025年1月共发生 3 次灾害。", body)
        self.assertNotIn("<script>", body)

    def test_html_escapes_script_content(self) -> None:
        """回答含 <script> 时分享页必须转义。"""
        store = _alice_store()
        assistant = store.add_message(
            self.session_id,
            "assistant",
            "<script>alert(1)</script>答案",
        )
        share = self.client.post(
            f"/api/sessions/{self.session_id}/messages/{assistant['message_id']}/share",
            headers=self.headers,
        )
        token = share.json()["token"]
        body = self.client.get(f"/share/{token}").text
        self.assertNotIn("<script>alert(1)</script>", body)
        self.assertIn("&lt;script&gt;", body)

    def test_missing_token_404(self) -> None:
        """不存在的 token 返回 404。"""
        response = self.client.get("/api/shared-messages/no-such-token")
        self.assertEqual(response.status_code, 404)

    def test_revoked_token_403(self) -> None:
        """撤销后的 token 返回 403（区分 404 与 403）。"""
        token = self._create_share()
        revoke = self.client.delete(
            f"/api/sessions/{self.session_id}/messages/{self.message_id}/share",
            headers=self.headers,
        )
        self.assertEqual(revoke.status_code, 200)
        response = self.client.get(f"/api/shared-messages/{token}")
        self.assertEqual(response.status_code, 403)
