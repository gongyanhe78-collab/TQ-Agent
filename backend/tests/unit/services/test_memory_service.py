# -*- coding: utf-8 -*-
"""P4 长期记忆服务单元测试：候选抽取/自动激活/画像缓存/删除联动（SQLite + 假 Redis）。"""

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
from app.services.memory_service import MemoryService
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _FakeRedis


class _FakeEmbedding:
    """假 Embedding：可开关可用性，向量固定维度。"""

    def __init__(self, available: bool = True) -> None:
        self.available = available

    def is_available(self) -> bool:
        return self.available

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


class _FakeVectorStore:
    """记录 upsert/delete 调用的假向量库。"""

    def __init__(self) -> None:
        self.upserted: list[dict] = []
        self.deleted: list[tuple[str, list[str]]] = []

    def upsert_memories(self, memories: list[dict]) -> None:
        self.upserted.extend(memories)

    def save(self, memories: list[dict]) -> None:
        self.upsert_memories(memories)

    def delete_memories(self, memory_ids: list[str], *, user_id: str) -> None:
        self.deleted.append((user_id, list(memory_ids)))

    def delete(self, memory_ids: list[str], *, user_id: str) -> None:
        self.delete_memories(memory_ids, user_id=user_id)

    def query_by_user(self, user_id, embedding, top_k, **kwargs) -> list[dict]:
        return []


class MemoryServiceTestCase(unittest.TestCase):
    """共享 SQLite 引擎、用户、仓储、Redis 与服务实例。"""

    def setUp(self) -> None:
        """重建内存表并构造 MemoryService（假 Redis + 假向量库）。"""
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
        self.fake_redis = _FakeRedis()
        self.redis = RedisClient("redis://fake", client=self.fake_redis)
        self.vector = _FakeVectorStore()
        self.embedding = _FakeEmbedding(available=True)
        self.service = MemoryService(
            repository=self.repo,
            vector_store=self.vector,
            redis_client=self.redis,
            embedding_client=self.embedding,
            profile_ttl_seconds=1800,
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestCandidateExtraction(MemoryServiceTestCase):
    """启发式候选抽取。"""

    def test_extracts_preference(self) -> None:
        """含偏好标记 + 灾种词 → preference 高置信度。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后重点关注暴雨"}],
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["memory_type"], "preference")
        self.assertEqual(candidates[0]["confidence"], 0.85)

    def test_extracts_region(self) -> None:
        """「以后关注…晋北地区」→ region。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后多关注晋北地区"}],
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["memory_type"], "region")
        self.assertEqual(candidates[0]["confidence"], 0.8)

    def test_plain_question_no_candidate(self) -> None:
        """普通问题（无偏好信号）不产生候选。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "2025年7月山西暴雨最大降水量是多少？"}],
        )
        self.assertEqual(candidates, [])


    def test_long_question_keeps_summary_only(self) -> None:
        """长问句含偏好信号 → 候选只保留结构化摘要，不写整段原文。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{
                "role": "user",
                "content": (
                    "昨日夜间至今日白天，山西晋东南出现极端暖区暴雨，"
                    "帮我分析一下并作出预警，以后重点关注这类极端暴雨。"
                ),
            }],
        )
        self.assertEqual(len(candidates), 1)
        content = candidates[0]["content"]
        self.assertIn("重点关注", content)
        self.assertNotIn("帮我分析", content)
        self.assertNotIn("晋东南出现极端暖区暴雨", content)
        self.assertLessEqual(len(content), 60)


    def test_summary_truncates_at_comma_not_raw_query(self) -> None:
        """标记在句首且后接原文 → 摘要截断到逗号，不带入后续原文。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{
                "role": "user",
                "content": (
                    "以后重点关注暴雨，昨日晋东南出现极端暖区暴雨"
                    "帮我分析一下并作出预警"
                ),
            }],
        )
        self.assertEqual(len(candidates), 1)
        content = candidates[0]["content"]
        self.assertEqual(content, "以后重点关注暴雨")
        self.assertNotIn("晋东南", content)


class TestIngestAndActivate(MemoryServiceTestCase):
    """候选写入、自动激活与向量联动。"""

    def test_low_confidence_first_is_candidate(self) -> None:
        """首次低置信度信号 → candidate（occurrences=1）。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后帮我留意天气变化"}],
        )
        results = self.service.ingest_candidates(self.user_id, candidates)
        self.assertEqual(results[0]["status"], "candidate")
        self.assertEqual(results[0]["metadata"]["occurrences"], 1)
        # 低置信度候选不写向量索引
        self.assertEqual(self.vector.upserted, [])

    def test_second_same_signal_activates(self) -> None:
        """同信号连续第 2 次 → 自动激活并写向量索引。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后帮我留意天气变化"}],
        )
        self.service.ingest_candidates(self.user_id, candidates)
        self.service.ingest_candidates(self.user_id, candidates)
        memories = self.repo.list_active(self.user_id)
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0]["metadata"]["occurrences"], 2)
        self.assertEqual(len(self.vector.upserted), 1)

    def test_high_confidence_directly_active(self) -> None:
        """置信度 ≥0.85 直接 active 并写向量索引。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后重点关注暴雨"}],
        )
        results = self.service.ingest_candidates(self.user_id, candidates)
        self.assertEqual(results[0]["status"], "active")
        self.assertEqual(len(self.vector.upserted), 1)

    def test_activate_and_delete(self) -> None:
        """手动确认激活低置信度候选 + 删除联动向量与画像缓存。"""
        candidates = self.service.extract_candidates(
            user_id=self.user_id,
            session_id="s-1",
            messages=[{"role": "user", "content": "以后帮我留意天气变化"}],
        )
        created = self.service.ingest_candidates(self.user_id, candidates)[0]
        result = self.service.activate(self.user_id, created["memory_id"])
        self.assertEqual(result["status"], "active")
        self.assertEqual(result["memory"]["status"], "active")
        deleted = self.service.delete(self.user_id, created["memory_id"])
        self.assertEqual(deleted["status"], "deleted")
        self.assertEqual(self.vector.deleted[-1][1], [created["memory_id"]])


class TestProfileCache(MemoryServiceTestCase):
    """Redis 画像缓存：一进会话即取、增删改立即失效。"""

    def test_context_text_cached_and_invalidated(self) -> None:
        """首次回源 PG 并回填缓存；再次读取走缓存；删除后缓存失效。"""
        self.service.ingest_candidates(
            self.user_id,
            self.service.extract_candidates(
                user_id=self.user_id,
                session_id="s-1",
                messages=[{"role": "user", "content": "以后重点关注暴雨"}],
            ),
        )
        text1 = self.service.context_text_for_user(self.user_id)
        self.assertIn("以后重点关注暴雨", text1)
        key = f"risk:user:{self.user_id}:profile"
        self.assertIn(key, self.fake_redis.data)
        # 再次读取命中缓存（即使 PG 数据被删也能读到缓存文本）
        text2 = self.service.context_text_for_user(self.user_id)
        self.assertEqual(text1, text2)
        # 删除后缓存失效，重新读取不再包含已删内容
        memories = self.repo.list_active(self.user_id)
        self.service.delete(self.user_id, memories[0]["memory_id"])
        text3 = self.service.context_text_for_user(self.user_id)
        self.assertNotIn("以后重点关注暴雨", text3)

    def test_redis_down_falls_back_to_pg(self) -> None:
        """Redis 不可用时直接回源 PG，不抛异常。"""
        from tests.unit.storage.test_redis_client import _BrokenRedis

        service = MemoryService(
            repository=self.repo,
            vector_store=None,
            redis_client=RedisClient("redis://broken", client=_BrokenRedis()),
            embedding_client=_FakeEmbedding(available=False),
        )
        service.ingest_candidates(
            self.user_id,
            service.extract_candidates(
                user_id=self.user_id,
                session_id="s-1",
                messages=[{"role": "user", "content": "以后重点关注大风"}],
            ),
        )
        text = service.context_text_for_user(self.user_id)
        self.assertIn("以后重点关注大风", text)


    def test_raw_question_memory_excluded_from_profile_text(self) -> None:
        """存量"原文型"active 记忆不进入画像文本（治存量污染）。"""
        self.repo.create(
            user_id=self.user_id,
            content="昨日夜间至今日白天，山西晋东南出现极端暖区暴雨，帮我分析一下并作出预警",
            memory_type="preference",
            confidence=0.85,
            status="active",
        )
        text = self.service.context_text_for_user(self.user_id)
        self.assertNotIn("晋东南", text)

    def test_profile_text_deduplicates_summary_memories(self) -> None:
        """相同摘要记忆多条 → 画像文本只渲染一条（渲染侧归一化去重）。"""
        for _ in range(2):
            self.repo.create(
                user_id=self.user_id,
                content="以后重点关注暴雨",
                memory_type="preference",
                confidence=0.85,
                status="active",
            )
        self.repo.create(
            user_id=self.user_id,
            content="以后重点关注大风",
            memory_type="preference",
            confidence=0.85,
            status="active",
        )
        text = self.service.context_text_for_user(self.user_id)
        self.assertEqual(text.count("重点关注暴雨"), 1)
        self.assertIn("重点关注大风", text)



class TestStructuredProfileWrite(MemoryServiceTestCase):
    """LLM 结构化画像写入（合并去重 + 状态/置信度策略）。"""

    def test_upsert_profile_extractions_creates_active(self) -> None:
        """置信度达标 → active 结构化行 + 向量索引 + 缓存失效。"""
        results = self.service.upsert_profile_extractions(
            self.user_id,
            [
                {
                    "category": "disaster",
                    "key": "关注灾种",
                    "value": "暴雨、冰雹",
                    "confidence": 0.92,
                    "summary": "用户希望重点关注暴雨、冰雹",
                    "quote": "以后重点关注暴雨和冰雹",
                    "custom_key": False,
                }
            ],
            source_session_id="s-1",
            source_message_id=9,
            default_status="active",
            min_confidence=0.6,
            low_confidence="keep",
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "active")
        self.assertEqual(results[0]["field_key"], "关注灾种")
        self.assertEqual(len(self.vector.upserted), 1)
        self.assertEqual(self.vector.upserted[0]["summary"], "用户希望重点关注暴雨、冰雹")
        # 画像文本渲染结构化 key：value
        text = self.service.context_text_for_user(self.user_id)
        self.assertIn("关注灾种：暴雨、冰雹", text)

    def test_low_confidence_keep_or_discard(self) -> None:
        """低置信度：keep=写 candidate；discard=不写。"""
        low = [{
            "category": "preference",
            "key": "回复格式",
            "value": "用表格",
            "confidence": 0.3,
            "summary": "",
            "quote": "",
            "custom_key": False,
        }]
        kept = self.service.upsert_profile_extractions(
            self.user_id, low,
            default_status="active", min_confidence=0.6, low_confidence="keep",
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["status"], "candidate")
        discarded = self.service.upsert_profile_extractions(
            self.user_id, low,
            default_status="active", min_confidence=0.6, low_confidence="discard",
        )
        self.assertEqual(discarded, [])

    def test_upsert_profile_extractions_same_key_overwrites(self) -> None:
        """同一 (category, key) 两次提取 → 覆盖升级 version+1，不堆积。"""
        first = self.service.upsert_profile_extractions(
            self.user_id,
            [{"category": "region", "key": "关注区域", "value": "晋北", "confidence": 0.8,
              "summary": "关注晋北", "quote": "", "custom_key": False}],
        )
        second = self.service.upsert_profile_extractions(
            self.user_id,
            [{"category": "region", "key": "关注区域", "value": "晋北、晋南", "confidence": 0.9,
              "summary": "关注晋北晋南", "quote": "", "custom_key": False}],
        )
        self.assertEqual(second[0]["memory_id"], first[0]["memory_id"])
        self.assertEqual(second[0]["version"], first[0]["version"] + 1)
        all_rows = self.repo.list_active(self.user_id, limit=50)
        self.assertEqual(len(all_rows), 1)

    def test_delete_all_for_user(self) -> None:
        """批量清空：软删全部 + 联动向量删除与缓存失效。"""
        self.service.upsert_profile_extractions(
            self.user_id,
            [{"category": "disaster", "key": "关注灾种", "value": "暴雨", "confidence": 0.9,
              "summary": "关注暴雨", "quote": "", "custom_key": False}],
        )
        self.service.context_text_for_user(self.user_id)  # 回填缓存
        cache_key = f"risk:user:{self.user_id}:profile"
        self.assertIn(cache_key, self.fake_redis.data)
        result = self.service.delete_all_for_user(self.user_id)
        self.assertEqual(result["status"], "deleted")
        self.assertEqual(result["deleted"], 1)
        self.assertNotIn(cache_key, self.fake_redis.data)
        self.assertEqual(len(self.vector.deleted), 1)
        self.assertEqual(len(self.vector.deleted[0][1]), 1)
        not_found = self.service.delete_all_for_user(self.user_id)
        self.assertEqual(not_found["status"], "not_found")


if __name__ == "__main__":
    unittest.main()
