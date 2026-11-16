"""P0 数据层单元测试：账号/会话/记忆仓储（SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base
from app.db.models import ChatSession, Message, User
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.repositories.memory_repository import MemoryRepository


def _now() -> datetime:
    """返回测试用 UTC 时间。"""
    return datetime.now(UTC)


class RepositoryTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的仓储测试基类。"""

    def setUp(self) -> None:
        """每个用例重建内存表，保证隔离，并开启外键级联（对齐 PostgreSQL 行为）。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        self.now = _now()
        self.user_id = "u-1"
        self.auth.create_user(
            user_id=self.user_id,
            username="alice",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=self.now,
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestAuthRepository(RepositoryTestCase):
    """账号与刷新令牌仓储读写。"""

    def test_create_and_read_user(self) -> None:
        """创建用户后可按用户名/编号读取，编号读取不返回密码哈希。"""
        user = self.auth.get_user_by_username("alice")
        self.assertEqual(user["user_id"], self.user_id)
        self.assertIn("password_hash", user)
        safe = self.auth.get_user_by_id(self.user_id)
        self.assertEqual(safe["username"], "alice")
        self.assertNotIn("password_hash", safe)

    def test_refresh_token_family_revoke(self) -> None:
        """撤销令牌族应同时撤销同族其它有效令牌。"""
        self.auth.create_refresh_token(
            token_id="t1", family_id="fam", user_id=self.user_id,
            token_hash="h1", expires_at=self.now, now=self.now,
        )
        self.auth.create_refresh_token(
            token_id="t2", family_id="fam", user_id=self.user_id,
            token_hash="h2", expires_at=self.now, now=self.now,
        )
        self.auth.revoke_token_family("fam", self.now)
        self.assertIsNotNone(self.auth.get_refresh_token("t1").revoked_at)
        self.assertIsNotNone(self.auth.get_refresh_token("t2").revoked_at)


class TestSessionStore(RepositoryTestCase):
    """会话、消息、运行记录与会话状态读写，且按用户隔离。"""

    def setUp(self) -> None:
        """构造当前用户与另一用户的会话仓储。"""
        super().setUp()
        self.store = SqlAlchemySessionStore(self.engine, self.user_id)
        self.other = SqlAlchemySessionStore(self.engine, "u-other")

    def test_create_list_get_session(self) -> None:
        """创建会话后可列出与读取；跨用户读不到。"""
        created = self.store.create_session("第一轮问答")
        self.assertEqual(created["title"], "第一轮问答")
        self.assertEqual(self.store.list_sessions()[0]["session_id"], created["session_id"])
        self.assertIsNone(self.other.get_session(created["session_id"]))

    def test_add_and_list_messages(self) -> None:
        """追加消息后按序读取，含 message_id 与 metadata。"""
        session_id = self.store.create_session()["session_id"]
        user_msg = self.store.add_message(session_id, "user", "2025年1月有几次灾害", {"filters": {}})
        assistant_msg = self.store.add_message(session_id, "assistant", "共 3 次", {"evidence_cases": [{"case_id": "c1"}]})
        self.assertLess(user_msg["message_id"], assistant_msg["message_id"])
        messages = self.store.list_messages(session_id)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["metadata"]["evidence_cases"][0]["case_id"], "c1")

    def test_previous_user_message(self) -> None:
        """读取指定消息之前最近一条用户消息（版本组来源）。"""
        session_id = self.store.create_session()["session_id"]
        self.store.add_message(session_id, "user", "问题A")
        self.store.add_message(session_id, "assistant", "回答A")
        self.store.add_message(session_id, "user", "问题B")
        assistant_b = self.store.add_message(session_id, "assistant", "回答B")
        prev = self.store.previous_user_message(session_id, assistant_b["message_id"])
        self.assertEqual(prev["content"], "问题B")

    def test_agent_state_roundtrip(self) -> None:
        """会话 Agent 状态保存后可读回（短期记忆权威状态）。"""
        session_id = self.store.create_session()["session_id"]
        self.store.save_agent_state(session_id, "conversation_memory", {"covered_message_id": 3, "recent_turns": []})
        state = self.store.get_agent_state(session_id, "conversation_memory")
        self.assertEqual(state["covered_message_id"], 3)

    def test_agent_run_lifecycle(self) -> None:
        """运行记录 start → finish → list，trace_id 对齐。"""
        session_id = self.store.create_session()["session_id"]
        run = self.store.start_agent_run(
            "run-1", session_id, "supervisor", "2025年7月灾害次数", metadata={"trace_id": "tr-1"},
        )
        self.assertEqual(run["status"], "running")
        finished = self.store.finish_agent_run(
            "run-1", "completed", answer="共 6 次", evidence_cases=[{"case_id": "c1"}],
        )
        self.assertEqual(finished["status"], "completed")
        runs = self.store.list_agent_runs(session_id)
        self.assertEqual(runs[0]["answer"], "共 6 次")
        self.assertIsNone(runs[0]["trace_id"])  # trace_id 由 metadata 单独记录，不回填字段

    def test_delete_session_cascades(self) -> None:
        """删除会话后消息与状态不可再读。"""
        session_id = self.store.create_session()["session_id"]
        self.store.add_message(session_id, "user", "问题")
        self.store.save_agent_state(session_id, "conversation_memory", {"covered_message_id": 1})
        self.assertTrue(self.store.delete_session(session_id))
        self.assertEqual(self.store.list_messages(session_id), [])
        self.assertIsNone(self.store.get_agent_state(session_id, "conversation_memory"))


class TestMemoryRepository(RepositoryTestCase):
    """长期记忆权威仓储：候选/激活/软删除与用户隔离。"""

    def setUp(self) -> None:
        """构造记忆仓储。"""
        super().setUp()
        self.mem = MemoryRepository(self.engine)

    def test_create_list_and_status(self) -> None:
        """创建候选记忆后可列出，状态可置为 active。"""
        created = self.mem.create(
            user_id=self.user_id, content="以后重点关注暴雨", memory_type="preference",
            confidence=0.85, status="candidate",
        )
        self.assertEqual(created["status"], "candidate")
        candidates = self.mem.list_candidates(self.user_id)
        self.assertEqual(candidates[0]["content"], "以后重点关注暴雨")
        activated = self.mem.set_status(self.user_id, created["memory_id"], "active")
        self.assertEqual(activated["status"], "active")
        self.assertEqual(len(self.mem.list_active(self.user_id)), 1)
        self.assertEqual(self.mem.list_candidates(self.user_id), [])

    def test_cross_user_isolation(self) -> None:
        """其它用户读不到、删不掉本用户记忆。"""
        created = self.mem.create(user_id=self.user_id, content="关注山西暴雨", memory_type="region")
        self.assertIsNone(self.mem.get("u-other", created["memory_id"]))
        self.assertFalse(self.mem.soft_delete("u-other", created["memory_id"]))
        self.assertIsNotNone(self.mem.get(self.user_id, created["memory_id"]))

    def test_soft_delete(self) -> None:
        """软删除后不再出现在列表，但记录保留。"""
        created = self.mem.create(user_id=self.user_id, content="偏好高温分析", memory_type="preference")
        self.assertTrue(self.mem.soft_delete(self.user_id, created["memory_id"]))
        self.assertEqual(self.mem.list_all(self.user_id), [])


if __name__ == "__main__":
    unittest.main()
