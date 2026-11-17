"""P0 Redis 客户端降级封装单元测试（使用假客户端，不依赖真实 Redis）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.storage.redis.client import RedisClient


class _FakeRedis:
    """内存假 Redis：支持本封装使用的最小命令集。"""

    def __init__(self) -> None:
        self.data: dict[str, object] = {}
        self.ttls: dict[str, int] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(
        self,
        key: str,
        value: str,
        nx: bool = False,
        ex: int | None = None,
    ) -> bool | None:
        if nx and key in self.data:
            return None
        self.data[key] = value
        if ex is not None:
            self.ttls[key] = int(ex)
        return True

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.data[key] = value
        self.ttls[key] = int(ttl)

    def rpush(self, key: str, value: str) -> int:
        rows = self.data.get(key) or []
        if isinstance(rows, list):
            rows.append(value)
        else:
            rows = [value]
        self.data[key] = rows
        return len(rows)

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        rows = self.data.get(key) or []
        return list(rows)[start : end + 1 if end >= 0 else None]

    def llen(self, key: str) -> int:
        rows = self.data.get(key) or []
        return len(rows)

    def delete(self, key: str) -> int:
        return 1 if self.data.pop(key, None) is not None else 0

    def expire(self, key: str, ttl: int) -> bool:
        self.ttls[key] = int(ttl)
        return True


class _BrokenRedis:
    """模拟 Redis 不可用的假客户端。"""

    def ping(self) -> bool:
        raise ConnectionError("connection refused")


class TestRedisClient(unittest.TestCase):
    """读写、TTL、降级行为。"""

    def test_json_roundtrip(self) -> None:
        """JSON 写读一致，且带 TTL。"""
        fake = _FakeRedis()
        client = RedisClient("redis://fake", client=fake)
        self.assertTrue(client.set_json("risk:k", {"a": 1}, ttl_seconds=60))
        self.assertEqual(client.get_json("risk:k"), {"a": 1})
        self.assertEqual(fake.ttls["risk:k"], 60)

    def test_pending_list(self) -> None:
        """写缓冲列表：追加与整段读取。"""
        fake = _FakeRedis()
        client = RedisClient("redis://fake", client=fake)
        self.assertTrue(client.rpush_json("risk:s:pending", {"message_id": 1}))
        self.assertTrue(client.rpush_json("risk:s:pending", {"message_id": 2}))
        rows = client.lrange_json("risk:s:pending")
        self.assertEqual([row["message_id"] for row in rows], [1, 2])
        self.assertEqual(client.llen("risk:s:pending"), 2)

    def test_degrade_on_failure(self) -> None:
        """连接失败后进入降级：读返回 None、写返回 False、列表为空。"""
        client = RedisClient("redis://broken", client=_BrokenRedis())
        self.assertFalse(client.ping())
        self.assertIsNone(client.get_json("risk:k"))
        self.assertFalse(client.set_json("risk:k", {"a": 1}))
        self.assertEqual(client.lrange_json("risk:s:pending"), [])
        self.assertEqual(client.llen("risk:s:pending"), 0)

    def test_disabled_always_degrade(self) -> None:
        """enabled=False 时任何操作直接降级。"""
        client = RedisClient("redis://x", enabled=False, client=_FakeRedis())
        self.assertFalse(client.ping())
        self.assertIsNone(client.get_json("risk:k"))


if __name__ == "__main__":
    unittest.main()
