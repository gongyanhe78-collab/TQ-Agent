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


if __name__ == "__main__":
    unittest.main()
