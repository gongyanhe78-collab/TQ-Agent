"""查询幂等注册表单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.query.idempotency import QueryIdempotencyRegistry
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _BrokenRedis, _FakeRedis


class QueryIdempotencyRegistryTest(unittest.TestCase):
    """user_id + key 必须只允许一次运行占位。"""

    def test_claim_is_atomic_and_complete_returns_cached_response(self) -> None:
        """首次占位成功，完成后可读取同一 run 与响应快照。"""
        redis = RedisClient("redis://fake", client=_FakeRedis())
        registry = QueryIdempotencyRegistry(redis, ttl_seconds=60)

        self.assertTrue(registry.claim(
            "idem-1",
            "u-1",
            run_id="run-1",
            session_id="session-1",
        ))
        self.assertFalse(registry.claim(
            "idem-1",
            "u-1",
            run_id="run-2",
            session_id="session-1",
        ))
        registry.complete(
            "idem-1",
            "u-1",
            run_id="run-1",
            session_id="session-1",
            response={"answer": "首次回答", "route": "structured_cases"},
        )

        entry = registry.lookup("idem-1", "u-1")
        self.assertIsNotNone(entry)
        self.assertEqual(entry["status"], "completed")
        self.assertEqual(entry["run_id"], "run-1")
        self.assertEqual(entry["response"]["answer"], "首次回答")

    def test_different_users_are_isolated(self) -> None:
        """相同幂等键在不同用户之间不得互相影响。"""
        registry = QueryIdempotencyRegistry(
            RedisClient("redis://fake", client=_FakeRedis()),
            ttl_seconds=60,
        )
        self.assertTrue(registry.claim("same", "u-1", run_id="r1", session_id="s1"))
        self.assertTrue(registry.claim("same", "u-2", run_id="r2", session_id="s2"))

    def test_redis_down_falls_back_to_process_memory(self) -> None:
        """Redis 故障时仍以内存锁保证单进程内幂等。"""
        registry = QueryIdempotencyRegistry(
            RedisClient("redis://broken", client=_BrokenRedis()),
            ttl_seconds=60,
        )
        self.assertTrue(registry.claim("idem", "u-1", run_id="r1", session_id="s1"))
        self.assertFalse(registry.claim("idem", "u-1", run_id="r2", session_id="s1"))


if __name__ == "__main__":
    unittest.main()
