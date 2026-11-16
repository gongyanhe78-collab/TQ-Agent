# -*- coding: utf-8 -*-
"""P3 短期记忆单元测试：会话内分层记忆 + 跨轮指代（SQLite + 假 Redis）。"""

from __future__ import annotations

import unittest
from datetime import UTC, datetime

from sqlalchemy import create_engine, event

from app.agents.supervisor.memory import ConversationMemoryManager, MEMORY_AGENT_TYPE
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.services.query.intent import parse_query_intent
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _BrokenRedis, _FakeRedis


def _case_ref(case_id: str, title: str = "") -> dict:
    """构造最小个例引用（字段与 _case_refs 契约一致）。"""
    return {
        "case_id": case_id,
        "title": title or f"{case_id} 灾害过程",
        "date_range": "2025-01-01~2025-01-03",
        "disaster_types": ["暴雨"],
        "affected_areas": ["晋北"],
        "source_pdf": "cases.pdf",
    }


def _turn(question: str, answer: str, run_id: str, case_ids: list[str]) -> dict:
    """构造一轮结构化记忆输入。"""
    return {
        "question": question,
        "answer": answer,
        "agent_type": "supervisor",
        "intent": "structured_cases",
        "retrieval_mode": "structured_cases",
        "case_refs": [_case_ref(cid) for cid in case_ids],
        "conditions": {},
        "run_id": run_id,
    }


class MemoryTestCase(unittest.TestCase):
    """共享 SQLite 引擎、用户、会话与记忆管理器的测试基类。"""

    def setUp(self) -> None:
        """重建内存表并构造会话内短期记忆管理器（Redis 假客户端注入）。"""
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
        self.store = self.store_for(self.user_id)
        self.session_id = self.store.create_session("记忆测试")["session_id"]
        self.fake = _FakeRedis()
        self.redis = RedisClient("redis://fake", client=self.fake)
        self.memory = ConversationMemoryManager(
            self.store,
            redis_client=self.redis,
            token_budget=6000,
            reserve_ratio=0.30,
            recent_turn_limit=6,
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestMemoryRefreshAndContext(MemoryTestCase):
    """refresh 写入与 build_context 读取。"""

    def test_refresh_then_build_context_returns_case_refs(self) -> None:
        """一轮回答写入后，下一轮可取回上一轮问题与 P1~P8 全部引用。"""
        case_ids = [f"P{i}" for i in range(1, 9)]
        self.memory.refresh(
            self.session_id,
            _turn("2025年1月到3月发生了多少次灾害", "共发生 8 次灾害", "run-1", case_ids),
        )
        packet = self.memory.build_context(self.session_id)
        refs = packet["available_case_refs"]
        self.assertEqual(len(refs), 8)
        self.assertEqual({ref["case_id"] for ref in refs}, set(case_ids))
        self.assertEqual(packet["previous_turn"]["question"], "2025年1月到3月发生了多少次灾害")
        self.assertEqual(packet["previous_turn"]["answer_summary"], "共发生 8 次灾害")

    def test_empty_session_returns_stable_packet(self) -> None:
        """无会话编号时返回结构稳定的空记忆包。"""
        packet = self.memory.build_context("")
        self.assertEqual(packet["version"], 2)
        self.assertEqual(packet["available_case_refs"], [])
        self.assertEqual(packet["recent_turns"], [])
        self.assertEqual(packet["previous_turn"], {})

    def test_refresh_is_idempotent_by_run_id(self) -> None:
        """同 run_id 重复 refresh 只保留一轮，不重复追加。"""
        turn = _turn("问题", "答案", "run-1", ["P1"])
        self.memory.refresh(self.session_id, turn)
        self.memory.refresh(self.session_id, turn)
        state = self.store.get_agent_state(self.session_id, MEMORY_AGENT_TYPE) or {}
        turns = list(state.get("recent_turns") or [])
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["run_id"], "run-1")


class TestCrossTurnReference(MemoryTestCase):
    """跨轮指代：「这8次/上述个例」能命中并携带上一轮引用。"""

    def test_intent_resolves_cross_turn_ref(self) -> None:
        """「分别描述一下这8次灾害情况」应识别为跨轮指代并带 8 个引用。"""
        case_ids = [f"P{i}" for i in range(1, 9)]
        self.memory.refresh(
            self.session_id,
            _turn("2025年1月到3月发生了多少次灾害", "共发生 8 次灾害", "run-1", case_ids),
        )
        packet = self.memory.build_context(self.session_id)
        intent = parse_query_intent("分别描述一下这8次灾害情况", memory=packet)
        self.assertTrue(intent.cross_turn_ref)
        self.assertEqual(len(intent.memory_case_refs), 8)
        self.assertEqual({ref["case_id"] for ref in intent.memory_case_refs}, set(case_ids))

    def test_ref_terms_without_memory_do_not_trigger(self) -> None:
        """没有记忆包（无可用个例引用）时，指代词不应误触发跨轮指代。"""
        intent = parse_query_intent("分别描述一下这8次灾害情况", memory=None)
        self.assertFalse(intent.cross_turn_ref)
        self.assertEqual(intent.memory_case_refs, ())

    def test_plain_new_question_not_marked_cross_turn(self) -> None:
        """普通新问题（无指代词）即使带记忆包也不应被标记为跨轮指代。"""
        case_ids = [f"P{i}" for i in range(1, 9)]
        self.memory.refresh(
            self.session_id,
            _turn("2025年1月到3月发生了多少次灾害", "共发生 8 次灾害", "run-1", case_ids),
        )
        packet = self.memory.build_context(self.session_id)
        intent = parse_query_intent("2025年7月山西暴雨最大降水量是多少？", memory=packet)
        self.assertFalse(intent.cross_turn_ref)
        self.assertEqual(intent.memory_case_refs, ())


class TestRedisAndPgPersistence(MemoryTestCase):
    """Redis 热层与 PG 权威回源。"""

    def test_redis_hot_layer_roundtrip(self) -> None:
        """refresh 后 Redis 有状态；新实例（无内存缓存）也能从 Redis 读到。"""
        self.memory.refresh(
            self.session_id,
            _turn("问题1", "答案1", "run-1", ["P1", "P2"]),
        )
        key = f"risk:session:{self.session_id}:memory"
        self.assertIn(key, self.fake.data)
        memory2 = ConversationMemoryManager(
            self.store_for(self.user_id),
            redis_client=self.redis,
            recent_turn_limit=6,
        )
        packet = memory2.build_context(self.session_id)
        self.assertEqual(len(packet["available_case_refs"]), 2)

    def test_pg_fallback_when_redis_empty(self) -> None:
        """Redis 被清空后，新实例应从 PG 回源并回填 Redis。"""
        self.memory.refresh(
            self.session_id,
            _turn("问题1", "答案1", "run-1", ["P1", "P2", "P3"]),
        )
        self.fake.data.clear()
        memory2 = ConversationMemoryManager(
            self.store_for(self.user_id),
            redis_client=self.redis,
            recent_turn_limit=6,
        )
        packet = memory2.build_context(self.session_id)
        self.assertEqual(len(packet["available_case_refs"]), 3)
        self.assertIn(f"risk:session:{self.session_id}:memory", self.fake.data)

    def test_redis_down_writes_pg_directly(self) -> None:
        """Redis 不可用时 refresh 直写 PG，状态不丢。"""
        broken = RedisClient("redis://broken", client=_BrokenRedis())
        memory2 = ConversationMemoryManager(
            self.store_for(self.user_id),
            redis_client=broken,
            recent_turn_limit=6,
        )
        memory2.refresh(self.session_id, _turn("问题1", "答案1", "run-1", ["P1"]))
        state = self.store.get_agent_state(self.session_id, MEMORY_AGENT_TYPE) or {}
        turns = list(state.get("recent_turns") or [])
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["case_refs"][0]["case_id"], "P1")


class TestCompression(MemoryTestCase):
    """分层压缩：轮数上限触发长期摘要。"""

    def test_exceeding_turn_limit_merges_to_long_term(self) -> None:
        """超过 recent_turn_limit（6 轮）后，最老轮次并入 long_term_summary。"""
        for i in range(1, 9):  # 8 轮 > 6
            self.memory.refresh(
                self.session_id,
                _turn(f"问题{i}", f"答案{i}", f"run-{i}", [f"P{i}"]),
            )
        packet = self.memory.build_context(self.session_id)
        self.assertTrue(packet["long_term_summary"])
        self.assertLessEqual(len(packet["recent_turns"]), 6)
        # 最老轮次并入长期摘要，其个例引用单独保留（P1 仍可找回）
        state = self.store.get_agent_state(self.session_id, MEMORY_AGENT_TYPE) or {}
        long_term_refs = state.get("long_term_case_refs") or []
        self.assertTrue(
            any(ref["case_id"] == "P1" for ref in long_term_refs)
            or "P1" in packet["long_term_summary"]
        )

    def test_budget_keeps_recent_turns_within_history_limit(self) -> None:
        """多轮大回答时，recent_turns 应在历史预算内并保留上一轮完整信息。"""
        manager = ConversationMemoryManager(
            self.store,
            redis_client=self.redis,
            token_budget=1500,  # 收紧预算，触发预算压缩
            reserve_ratio=0.30,
            recent_turn_limit=6,
        )
        for i in range(1, 7):
            manager.refresh(
                self.session_id,
                _turn(f"问题{i}", "详细回答。" * 120, f"run-{i}", [f"P{i}"]),
            )
        packet = manager.build_context(self.session_id)
        # 预算超限时触发单轮瘦身：上一轮回答摘要压到 ≤360 字，问题与引用不丢
        self.assertLessEqual(len(packet["previous_turn"]["answer_summary"]), 360)
        self.assertEqual(packet["previous_turn"]["question"], "问题6")
        # 压缩后最近轮次收敛到 ≤ 轮数上限
        self.assertLessEqual(len(packet["recent_turns"]), 6)


if __name__ == "__main__":
    unittest.main()
