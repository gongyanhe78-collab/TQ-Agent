# -*- coding: utf-8 -*-
"""P4 长期记忆仓储单元测试：CRUD、软删除、跨用户隔离、去重匹配（SQLite）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base
from app.db.repositories import AuthRepository
from app.repositories.memory_repository import MemoryRepository


class MemoryRepositoryTestCase(unittest.TestCase):
    """共享 SQLite 引擎与两个测试用户的仓储基类。"""

    def setUp(self) -> None:
        """重建内存表并创建 alice/bob 两个用户。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        now = datetime.now(UTC)
        for user_id, username in (("u-alice", "alice"), ("u-bob", "bob")):
            self.auth.create_user(
                user_id=user_id,
                username=username,
                password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
                role="user",
                now=now,
            )
        self.repo = MemoryRepository(self.engine)

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestMemoryCrud(MemoryRepositoryTestCase):
    """记忆事实的增删改查。"""

    def test_create_and_get(self) -> None:
        """创建后能按用户读回，字段投影完整。"""
        created = self.repo.create(
            user_id="u-alice",
            content="以后重点关注暴雨",
            memory_type="preference",
            confidence=0.85,
            status="active",
            source_session_id="s-1",
            source_message_id=3,
        )
        self.assertTrue(created["memory_id"].startswith("memory-"))
        fetched = self.repo.get("u-alice", created["memory_id"])
        self.assertEqual(fetched["content"], "以后重点关注暴雨")
        self.assertEqual(fetched["memory_type"], "preference")
        self.assertEqual(fetched["status"], "active")
        self.assertEqual(fetched["source_session_id"], "s-1")
        self.assertEqual(fetched["source_message_id"], 3)

    def test_list_active_excludes_deleted(self) -> None:
        """list_active 只返回未删除的 active 记忆。"""
        m1 = self.repo.create(user_id="u-alice", content="以后重点关注暴雨", status="active")
        m2 = self.repo.create(user_id="u-alice", content="以后重点关注大风", status="candidate")
        self.repo.create(user_id="u-alice", content="已删除记忆", status="active")
        deleted = self.repo.create(user_id="u-alice", content="将被删除", status="active")
        self.repo.soft_delete("u-alice", deleted["memory_id"])
        active = [item["memory_id"] for item in self.repo.list_active("u-alice", limit=50)]
        self.assertIn(m1["memory_id"], active)
        self.assertNotIn(m2["memory_id"], active)  # candidate 不在 active
        self.assertNotIn(deleted["memory_id"], active)

    def test_list_all_merges_active_and_candidate(self) -> None:
        """记忆管理页合并列表同时含 active 与 candidate。"""
        self.repo.create(user_id="u-alice", content="偏好A", status="active")
        self.repo.create(user_id="u-alice", content="候选B", status="candidate")
        items = self.repo.list_all("u-alice", limit=50)
        contents = {item["content"] for item in items}
        self.assertEqual(contents, {"偏好A", "候选B"})

    def test_user_isolation(self) -> None:
        """跨用户读写隔离：bob 读不到 alice 的记忆，也删不掉。"""
        created = self.repo.create(user_id="u-alice", content="alice偏好", status="active")
        self.assertIsNone(self.repo.get("u-bob", created["memory_id"]))
        self.assertFalse(self.repo.soft_delete("u-bob", created["memory_id"]))
        self.assertIsNotNone(self.repo.get("u-alice", created["memory_id"]))

    def test_find_by_content_normalizes_whitespace(self) -> None:
        """按规范化内容去重：空白差异视为同一信号。"""
        first = self.repo.create(user_id="u-alice", content="以后  重点关注 暴雨", status="candidate")
        found = self.repo.find_by_content("u-alice", "以后重点关注暴雨")
        self.assertIsNotNone(found)
        self.assertEqual(found["memory_id"], first["memory_id"])

    def test_update_status_and_content(self) -> None:
        """状态与正文更新生效。"""
        created = self.repo.create(user_id="u-alice", content="候选", status="candidate")
        self.assertTrue(self.repo.update_status("u-alice", created["memory_id"], "active"))
        updated = self.repo.update_content(
            "u-alice", created["memory_id"], content="改后正文", memory_type="region", confidence=0.9
        )
        self.assertEqual(updated["status"], "active")
        self.assertEqual(updated["content"], "改后正文")
        self.assertEqual(updated["memory_type"], "region")
        self.assertAlmostEqual(updated["confidence"], 0.9)

    def test_profile_upsert_and_get(self) -> None:
        """用户画像 upsert 增量合并 preferences。"""
        first = self.repo.profile_upsert("u-alice", preferences={"关注区域": "晋北"})
        self.assertEqual(first["preferences"], {"关注区域": "晋北"})
        second = self.repo.profile_upsert("u-alice", preferences={"关注灾种": "暴雨"})
        self.assertEqual(second["preferences"], {"关注区域": "晋北", "关注灾种": "暴雨"})
        self.assertGreaterEqual(second["profile_version"], first["profile_version"])
        fetched = self.repo.profile_get("u-alice")
        self.assertEqual(fetched["preferences"]["关注灾种"], "暴雨")



class TestStructuredProfileField(MemoryRepositoryTestCase):
    """结构化画像字段（memory_items 合并 user_profiles 语义）。"""

    def test_upsert_creates_structured_row(self) -> None:
        """upsert_profile_field 新建结构化行并完整投影。"""
        created = self.repo.upsert_profile_field(
            "u-alice",
            category="disaster",
            field_key="关注灾种",
            field_value="暴雨、冰雹",
            summary="用户希望重点关注暴雨、冰雹等灾种",
            confidence=0.9,
            status="active",
            source_session_id="s-1",
            source_message_id=7,
        )
        self.assertEqual(created["category"], "disaster")
        self.assertEqual(created["field_key"], "关注灾种")
        self.assertEqual(created["field_value"], "暴雨、冰雹")
        self.assertEqual(created["extraction_mode"], "llm")
        self.assertEqual(created["memory_type"], "disaster")
        self.assertEqual(created["content"], "用户希望重点关注暴雨、冰雹等灾种")
        fetched = self.repo.find_by_category_key("u-alice", "disaster", "关注灾种")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["memory_id"], created["memory_id"])

    def test_upsert_same_key_updates_version(self) -> None:
        """同 (category, field_key) 覆盖升级：version+1 且不产生重复行。"""
        first = self.repo.upsert_profile_field(
            "u-alice",
            category="disaster",
            field_key="关注灾种",
            field_value="暴雨",
            status="active",
        )
        second = self.repo.upsert_profile_field(
            "u-alice",
            category="disaster",
            field_key="关注灾种",
            field_value="暴雨、冰雹",
            status="active",
        )
        self.assertEqual(second["memory_id"], first["memory_id"])
        self.assertEqual(second["version"], first["version"] + 1)
        self.assertEqual(second["field_value"], "暴雨、冰雹")
        active = self.repo.list_active("u-alice", limit=50)
        self.assertEqual(len(active), 1)

    def test_upsert_candidate_does_not_downgrade_active(self) -> None:
        """新提取 candidate 不会把已有 active 行降级。"""
        self.repo.upsert_profile_field(
            "u-alice",
            category="preference",
            field_key="回复格式",
            field_value="用表格",
            status="active",
        )
        updated = self.repo.upsert_profile_field(
            "u-alice",
            category="preference",
            field_key="回复格式",
            field_value="用表格和图表",
            confidence=0.3,
            status="candidate",
        )
        self.assertEqual(updated["status"], "active")
        self.assertEqual(updated["field_value"], "用表格和图表")

    def test_find_by_category_key_user_isolation(self) -> None:
        """跨用户结构化查询隔离。"""
        self.repo.upsert_profile_field(
            "u-alice",
            category="region",
            field_key="关注区域",
            field_value="晋北",
            status="active",
        )
        self.assertIsNone(self.repo.find_by_category_key("u-bob", "region", "关注区域"))

    def test_soft_delete_user_memories_returns_ids(self) -> None:
        """批量软删返回被删 memory_id 列表且状态置 deleted。"""
        m1 = self.repo.create(user_id="u-alice", content="偏好A", status="active")
        m2 = self.repo.create(user_id="u-alice", content="候选B", status="candidate")
        self.repo.create(user_id="u-bob", content="bob的", status="active")
        deleted_ids = self.repo.soft_delete_user_memories("u-alice")
        self.assertEqual(set(deleted_ids), {m1["memory_id"], m2["memory_id"]})
        self.assertEqual(self.repo.get("u-alice", m1["memory_id"])["status"], "deleted")
        # bob 的记忆不受影响
        self.assertEqual(len(self.repo.list_active("u-bob", limit=50)), 1)


class TestProfileExtractionCursor(MemoryRepositoryTestCase):
    """画像提取游标：创建/推进/兜底扫描。"""

    def _create_session_with_messages(self, session_id: str, user_id: str) -> None:
        """直接用 ORM 创建会话与两条消息（message_id 自增）。"""
        from app.db.base import utc_now
        from app.db.models import ChatSession, Message
        from sqlalchemy.orm import Session as OrmSession

        with OrmSession(self.engine) as session:
            session.add(ChatSession(
                session_id=session_id,
                user_id=user_id,
                title="测试会话",
                created_at=utc_now(),
                updated_at=utc_now(),
            ))
            session.flush()
            for role, content in (("user", "以后重点关注暴雨"), ("assistant", "好的")):
                session.add(Message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    created_at=utc_now(),
                ))
            session.commit()

    def test_cursor_create_and_advance_only_forward(self) -> None:
        """游标创建后可推进，且 last_message_id 只前进不回退。"""
        created = self.repo.profile_cursor_update(
            "s-1", "u-alice", last_message_id=5, status="ok"
        )
        self.assertEqual(created["session_id"], "s-1")
        self.assertEqual(created["last_message_id"], 5)
        advanced = self.repo.profile_cursor_update(
            "s-1", "u-alice", last_message_id=10, status="ok"
        )
        self.assertEqual(advanced["last_message_id"], 10)
        # 回退请求被忽略
        regressed = self.repo.profile_cursor_update(
            "s-1", "u-alice", last_message_id=3, status="ok"
        )
        self.assertEqual(regressed["last_message_id"], 10)

    def test_pending_extraction_sessions(self) -> None:
        """兜底扫描：有新消息且未提取的会话出现，推进游标后消失。"""
        self._create_session_with_messages("s-pending", "u-alice")
        pending = self.repo.pending_extraction_sessions(limit=10)
        self.assertTrue(any(item["session_id"] == "s-pending" for item in pending))
        # 推进游标到最新消息后不再出现
        from app.db.models import Message
        from sqlalchemy import func, select
        from sqlalchemy.orm import Session as OrmSession

        with OrmSession(self.engine) as session:
            max_id = session.scalar(
                select(func.max(Message.message_id)).where(Message.session_id == "s-pending")
            ) or 0
        self.repo.profile_cursor_update(
            "s-pending", "u-alice", last_message_id=int(max_id), status="ok"
        )
        pending_after = self.repo.pending_extraction_sessions(limit=10)
        self.assertFalse(any(item["session_id"] == "s-pending" for item in pending_after))


if __name__ == "__main__":
    unittest.main()
