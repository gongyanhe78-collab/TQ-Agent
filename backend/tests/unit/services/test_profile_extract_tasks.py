# -*- coding: utf-8 -*-
"""画像提取后台任务服务单元测试：增量游标 / 结构化写入 / 失败不推进（SQLite）。"""

from __future__ import annotations

import asyncio
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base, utc_now
from app.db.models import ChatSession, Message
from app.db.repositories import AuthRepository
from app.repositories.memory_repository import MemoryRepository
from app.services.profile_extract_tasks import ProfileExtractionTaskService
from app.services.profile_extractor import ProfileExtractionResult


class _FakeStore:
    """按会话返回预设消息的假会话仓储。"""

    def __init__(self, messages_by_session: dict[str, list[dict]]) -> None:
        self.messages_by_session = messages_by_session

    def list_messages(self, session_id: str) -> list[dict]:
        """返回消息副本（按 message_id 升序）。"""
        return sorted(
            list(self.messages_by_session.get(str(session_id), [])),
            key=lambda item: int(item.get("message_id") or 0),
        )


class _FakeExtractor:
    """可编程返回提取结果的假提取器。"""

    def __init__(self, result: ProfileExtractionResult | None = None, raise_error: bool = False):
        self.result = result or ProfileExtractionResult(has_profile=False)
        self.raise_error = raise_error
        self.calls = 0

    def extract(self, user_id, session_id, messages, model=None):
        """返回预设结果或抛异常。"""
        self.calls += 1
        if self.raise_error:
            raise RuntimeError("模型超时")
        return self.result


class ProfileExtractionTaskServiceTestCase(unittest.TestCase):
    """共享 SQLite 引擎、用户、会话与消息。"""

    def setUp(self) -> None:
        """重建内存表并创建用户与两个会话。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        self.user_id = "u-alice"
        self.auth.create_user(
            user_id=self.user_id,
            username="alice",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=datetime.now(UTC),
        )
        self.repo = MemoryRepository(self.engine)
        # 用 ORM 插入会话与消息（保证 metadata 默认值生效）。
        from sqlalchemy.orm import Session as OrmSession

        with OrmSession(self.engine) as session:
            session.add(ChatSession(
                session_id="s-1",
                user_id=self.user_id,
                title="测试会话",
                created_at=utc_now(),
                updated_at=utc_now(),
            ))
            session.flush()
            session.add(Message(
                session_id="s-1",
                role="user",
                content="以后重点关注暴雨",
                created_at=utc_now(),
            ))
            session.add(Message(
                session_id="s-1",
                role="assistant",
                content="好的",
                created_at=utc_now(),
            ))
            session.commit()

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def _message_ids(self, session_id: str) -> list[int]:
        """读取会话全部消息编号（升序）。"""
        from sqlalchemy import func, select

        with self.engine.connect() as conn:
            rows = conn.execute(
                select(Message.message_id)
                .where(Message.session_id == session_id)
                .order_by(Message.message_id.asc())
            ).all()
            return [int(row[0]) for row in rows]

    def _service(self, extractor: _FakeExtractor, settings: SimpleNamespace) -> ProfileExtractionTaskService:
        """构造任务服务（假 store 从 DB 读取真实消息，保证增量逻辑可测）。"""
        from sqlalchemy import select

        with self.engine.connect() as conn:
            rows = conn.execute(
                select(Message.session_id, Message.message_id, Message.role, Message.content)
            ).all()
        by_session: dict[str, list[dict]] = {}
        for session_id, message_id, role, content in rows:
            by_session.setdefault(str(session_id), []).append({
                "message_id": int(message_id),
                "role": str(role),
                "content": str(content),
            })
        store = _FakeStore(by_session)
        return ProfileExtractionTaskService(
            repository=self.repo,
            extractor=extractor,
            session_store_for=lambda uid: store,
            memory_service_for=lambda uid: None,
            settings=settings,
        )


class TestProfileExtractionRun(ProfileExtractionTaskServiceTestCase):
    """_run 增量提取闭环。"""

    def test_run_writes_structured_and_advances_cursor(self) -> None:
        """有画像 → 写结构化行并推进游标到最新消息。"""
        extractor = _FakeExtractor(
            ProfileExtractionResult(
                has_profile=True,
                extractions=[{
                    "category": "disaster",
                    "key": "关注灾种",
                    "value": "暴雨",
                    "confidence": 0.9,
                    "summary": "关注暴雨",
                    "quote": "",
                    "custom_key": False,
                }],
            )
        )
        settings = SimpleNamespace(
            memory_extract_enabled=True,
            dashscope_api_key="fake-key",
            memory_extract_model="",
            memory_extract_default_status="active",
            memory_extract_min_confidence=0.6,
            memory_extract_low_confidence="keep",
            memory_extract_sweep_interval_seconds=300,
            memory_extract_batch_limit=50,
        )
        service = self._service(extractor, settings)
        # memory_service_for 用真实仓储服务写结构化行。
        from app.services.memory_service import MemoryService
        service.memory_service_for = lambda uid: MemoryService(
            repository=self.repo, vector_store=None, redis_client=None, embedding_client=None
        )
        asyncio.run(service._run(self.user_id, "s-1"))
        max_id = max(self._message_ids("s-1"))
        cursor = self.repo.profile_cursor_get("s-1")
        self.assertEqual(cursor["status"], "ok")
        self.assertEqual(cursor["last_message_id"], max_id)
        active = self.repo.list_active(self.user_id, limit=50)
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["field_key"], "关注灾种")

    def test_run_no_profile_advances_cursor_no_rows(self) -> None:
        """无画像 → 游标推进且不写任何行。"""
        extractor = _FakeExtractor(ProfileExtractionResult(has_profile=False))
        settings = SimpleNamespace(
            memory_extract_enabled=True,
            dashscope_api_key="fake-key",
            memory_extract_model="",
            memory_extract_default_status="active",
            memory_extract_min_confidence=0.6,
            memory_extract_low_confidence="keep",
        )
        service = self._service(extractor, settings)
        asyncio.run(service._run(self.user_id, "s-1"))
        cursor = self.repo.profile_cursor_get("s-1")
        self.assertEqual(cursor["status"], "ok")
        self.assertEqual(cursor["last_message_id"], max(self._message_ids("s-1")))
        self.assertEqual(self.repo.list_all(self.user_id, limit=50), [])

    def test_run_failure_keeps_cursor(self) -> None:
        """模型失败 → 状态 failed 且游标不前移（下次重试同一批）。"""
        extractor = _FakeExtractor(raise_error=True)
        settings = SimpleNamespace(
            memory_extract_enabled=True,
            dashscope_api_key="fake-key",
            memory_extract_model="",
            memory_extract_default_status="active",
            memory_extract_min_confidence=0.6,
            memory_extract_low_confidence="keep",
        )
        service = self._service(extractor, settings)
        asyncio.run(service._run(self.user_id, "s-1"))
        cursor = self.repo.profile_cursor_get("s-1")
        self.assertEqual(cursor["status"], "failed")
        self.assertEqual(cursor["last_message_id"], 0)
        self.assertEqual(self.repo.list_all(self.user_id, limit=50), [])


class TestProfileExtractionSchedule(ProfileExtractionTaskServiceTestCase):
    """schedule 入口：开关与 key 判定。"""

    def test_schedule_disabled_without_key(self) -> None:
        """未配置模型 key → 返回 disabled 且不登记任务。"""
        settings = SimpleNamespace(
            memory_extract_enabled=True,
            dashscope_api_key="",
            memory_extract_model="",
        )
        service = self._service(_FakeExtractor(), settings)
        result = service.schedule(self.user_id, "s-1")
        self.assertEqual(result["status"], "disabled")
        self.assertFalse(result["ok"])

    def test_schedule_disabled_by_switch(self) -> None:
        """总开关关闭 → disabled。"""
        settings = SimpleNamespace(
            memory_extract_enabled=False,
            dashscope_api_key="fake-key",
            memory_extract_model="",
        )
        service = self._service(_FakeExtractor(), settings)
        result = service.schedule(self.user_id, "s-1")
        self.assertEqual(result["status"], "disabled")

    def test_schedule_returns_scheduled_and_completes(self) -> None:
        """事件循环内 schedule → 登记任务并最终推进游标。"""
        extractor = _FakeExtractor(ProfileExtractionResult(has_profile=False))
        settings = SimpleNamespace(
            memory_extract_enabled=True,
            dashscope_api_key="fake-key",
            memory_extract_model="",
            memory_extract_default_status="active",
            memory_extract_min_confidence=0.6,
            memory_extract_low_confidence="keep",
        )
        service = self._service(extractor, settings)
        async def run() -> None:
            result = service.schedule(self.user_id, "s-1")
            self.assertEqual(result["status"], "scheduled")
            # 等待后台任务完成（最多 2 秒）。
            for _ in range(200):
                if not service.tasks:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(service.tasks, set())
        asyncio.run(run())
        cursor = self.repo.profile_cursor_get("s-1")
        self.assertEqual(cursor["status"], "ok")


if __name__ == "__main__":
    unittest.main()
