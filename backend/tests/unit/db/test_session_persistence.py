"""P2 会话持久化单元测试：写缓冲 + flush 落库 + 降级直写（SQLite + 假 Redis）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.services.session_persistence import SessionPersistence
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _BrokenRedis, _FakeRedis


class PersistenceTestCase(unittest.TestCase):
    """共享 SQLite 引擎与会话仓储的持久化测试基类。"""

    def setUp(self) -> None:
        """重建内存表并构造 SessionPersistence（flush 延迟为 0 便于同步验证）。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        self.user_id = "u-1"
        self.auth.create_user(
            user_id=self.user_id,
            username="alice",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=datetime.now(UTC),
        )
        self.store_for = lambda uid: SqlAlchemySessionStore(self.engine, str(uid))
        self.fake = _FakeRedis()
        self.redis = RedisClient("redis://fake", client=self.fake)
        self.persistence = SessionPersistence(
            self.store_for,
            self.redis,
            flush_idle_seconds=0,
            flush_batch_size=20,
        )
        self.session_id = self.store_for(self.user_id).create_session("测试会话")["session_id"]

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestPendingAndFlush(PersistenceTestCase):
    """写缓冲与 flush 落库。"""

    def test_pending_then_flush_persists_messages(self) -> None:
        """缓冲消息 flush 后写入 PG，且缓冲被清空。"""
        self.persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        self.persistence.pending_message(
            self.user_id, self.session_id, "assistant", "回答", {"route": "fast"}
        )
        pending = self.persistence.list_pending_messages(self.user_id, self.session_id)
        self.assertEqual([m["role"] for m in pending], ["user", "assistant"])
        count = self.persistence.flush(self.user_id, self.session_id)
        self.assertEqual(count, 2)
        messages = self.store_for(self.user_id).list_messages(self.session_id)
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1]["metadata"]["route"], "fast")
        self.assertEqual(self.persistence.list_pending_messages(self.user_id, self.session_id), [])

    def test_flush_is_idempotent(self) -> None:
        """第二次 flush 无待处理记录返回 0，不会重复写消息。"""
        self.persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        self.assertEqual(self.persistence.flush(self.user_id, self.session_id), 1)
        self.assertEqual(self.persistence.flush(self.user_id, self.session_id), 0)
        messages = self.store_for(self.user_id).list_messages(self.session_id)
        self.assertEqual(len(messages), 1)

    def test_pending_agent_run_flushed_with_trace_id(self) -> None:
        """运行记录 flush 后含 trace_id、证据与回答。"""
        self.persistence.pending_agent_run(
            user_id=self.user_id,
            session_id=self.session_id,
            run_id="run-abc",
            agent_type="supervisor",
            question="问题",
            answer="回答",
            trace_id="trace-1",
            evidence={"cases": [{"case_id": "c1"}]},
            metadata={"route": "deep"},
        )
        self.assertEqual(self.persistence.flush(self.user_id, self.session_id), 1)
        run = self.store_for(self.user_id).get_agent_run(self.session_id, "run-abc")
        self.assertIsNotNone(run)
        self.assertEqual(run["trace_id"], "trace-1")
        self.assertEqual(run["answer"], "回答")
        self.assertEqual(run["evidence"]["cases"][0]["case_id"], "c1")
        self.assertEqual(run["metadata"]["route"], "deep")

    def test_cancelled_run_persists_partial_status(self) -> None:
        """取消运行必须落 cancelled 状态并保留 partial 元数据。"""
        self.persistence.pending_agent_run(
            user_id=self.user_id,
            session_id=self.session_id,
            run_id="run-cancelled",
            agent_type="supervisor",
            question="问题",
            answer="已生成的部分回答",
            status="cancelled",
            metadata={"partial": True, "termination_reason": "cancelled_by_client"},
        )
        self.assertEqual(self.persistence.flush(self.user_id, self.session_id), 1)
        run = self.store_for(self.user_id).get_agent_run(
            self.session_id, "run-cancelled"
        )
        self.assertIsNotNone(run)
        self.assertEqual(run["status"], "cancelled")
        self.assertTrue(run["metadata"]["partial"])

    def test_clear_pending(self) -> None:
        """clear_pending 清空写缓冲（删除会话前调用）。"""
        self.persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        self.assertTrue(self.persistence.clear_pending(self.user_id, self.session_id))
        self.assertEqual(self.persistence.list_pending_messages(self.user_id, self.session_id), [])


class TestFlushTurn(PersistenceTestCase):
    """轮次结束立即落库并回传本轮消息编号。"""

    def test_flush_turn_returns_message_ids(self) -> None:
        """flush_turn 落库后返回 user/assistant 的 PG message_id，且缓冲清空。"""
        self.persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        self.persistence.pending_message(
            self.user_id, self.session_id, "assistant", "回答", {"route": "fast"}
        )
        self.persistence.pending_agent_run(
            user_id=self.user_id,
            session_id=self.session_id,
            run_id="run-turn",
            agent_type="supervisor",
            question="问题",
            answer="回答",
        )
        ids = self.persistence.flush_turn(self.user_id, self.session_id)
        self.assertIsNotNone(ids.get("user_message_id"))
        self.assertIsNotNone(ids.get("assistant_message_id"))
        self.assertLess(int(ids["user_message_id"]), int(ids["assistant_message_id"]))
        # 缓冲已清空，第二次 flush_turn 返回空字典且不重复写消息。
        self.assertEqual(self.persistence.flush_turn(self.user_id, self.session_id), {})
        messages = self.store_for(self.user_id).list_messages(self.session_id)
        self.assertEqual(len(messages), 2)

    def test_flush_turn_redis_down_reads_pg_tail(self) -> None:
        """Redis 降级直写：flush_turn 从 PG 尾部回读消息编号。"""
        broken = RedisClient("redis://broken", client=_BrokenRedis())
        persistence = SessionPersistence(self.store_for, broken, flush_idle_seconds=0)
        persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        persistence.pending_message(self.user_id, self.session_id, "assistant", "回答")
        ids = persistence.flush_turn(self.user_id, self.session_id)
        self.assertIsNotNone(ids.get("user_message_id"))
        self.assertIsNotNone(ids.get("assistant_message_id"))
        self.assertLess(int(ids["user_message_id"]), int(ids["assistant_message_id"]))


class TestDegradedFallback(PersistenceTestCase):
    """Redis 不可用时直写 PG 的降级链路。"""

    def test_redis_down_writes_directly(self) -> None:
        """Redis 不可用：pending_message 直写 PG 成功。"""
        broken = RedisClient("redis://broken", client=_BrokenRedis())
        persistence = SessionPersistence(self.store_for, broken, flush_idle_seconds=0)
        self.assertTrue(
            persistence.pending_message(self.user_id, self.session_id, "user", "问题")
        )
        messages = self.store_for(self.user_id).list_messages(self.session_id)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")

    def test_redis_down_run_writes_directly(self) -> None:
        """Redis 不可用：pending_agent_run 直写 PG 成功。"""
        broken = RedisClient("redis://broken", client=_BrokenRedis())
        persistence = SessionPersistence(self.store_for, broken, flush_idle_seconds=0)
        self.assertTrue(
            persistence.pending_agent_run(
                user_id=self.user_id,
                session_id=self.session_id,
                run_id="run-x",
                agent_type="supervisor",
                question="问题",
                answer="回答",
                trace_id="t1",
            )
        )
        run = self.store_for(self.user_id).get_agent_run(self.session_id, "run-x")
        self.assertIsNotNone(run)
        self.assertEqual(run["trace_id"], "t1")


if __name__ == "__main__":
    unittest.main()
