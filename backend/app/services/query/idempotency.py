"""查询幂等注册表：Redis 原子占位，进程内存自动降级。"""

from __future__ import annotations

import threading
import time
from typing import Any

from app.storage.redis.client import RedisClient


class QueryIdempotencyRegistry:
    """以 user_id + idempotency_key 记录请求运行和响应快照。

    参数说明：
        redis_client: 项目 Redis 降级封装。
        ttl_seconds: 幂等键保留时间。
        prefix: 缓存键统一前缀。
    """

    def __init__(
        self,
        redis_client: RedisClient,
        *,
        ttl_seconds: int = 3600,
        prefix: str = "risk",
    ) -> None:
        """初始化注册表与内存降级表。"""
        self.redis = redis_client
        self.ttl_seconds = max(60, int(ttl_seconds))
        self.prefix = str(prefix or "risk")
        self._memory: dict[str, tuple[dict[str, Any], float]] = {}
        self._lock = threading.Lock()

    def claim(
        self,
        key: str,
        user_id: str,
        *,
        run_id: str,
        session_id: str,
    ) -> bool:
        """原子占位；键已存在返回 False。"""
        normalized = self._key(key, user_id)
        entry = {
            "run_id": str(run_id),
            "session_id": str(session_id),
            "status": "running",
            "updated_at": time.time(),
        }
        stored = self.redis.set_json_if_absent(
            normalized,
            entry,
            self.ttl_seconds,
        )
        if stored is not None:
            return stored
        return self._claim_memory(normalized, entry)

    def complete(
        self,
        key: str,
        user_id: str,
        *,
        run_id: str,
        session_id: str,
        response: dict[str, Any],
        status: str = "completed",
    ) -> None:
        """登记终态和可重放响应快照。"""
        self._store(
            key,
            user_id,
            {
                "run_id": str(run_id),
                "session_id": str(session_id),
                "status": str(status),
                "response": _response_snapshot(response),
                "updated_at": time.time(),
            },
        )

    def fail(
        self,
        key: str,
        user_id: str,
        *,
        run_id: str,
        session_id: str,
        error: str,
    ) -> None:
        """登记失败状态，供后续排查和重试。"""
        self._store(
            key,
            user_id,
            {
                "run_id": str(run_id),
                "session_id": str(session_id),
                "status": "failed",
                "error": str(error)[:300],
                "updated_at": time.time(),
            },
        )

    def lookup(self, key: str, user_id: str) -> dict[str, Any] | None:
        """读取幂等记录；不存在或过期返回 None。"""
        normalized = self._key(key, user_id)
        value = self.redis.get_json(normalized)
        if isinstance(value, dict):
            return value
        with self._lock:
            existing = self._memory.get(normalized)
            if existing is None or existing[1] <= time.monotonic():
                self._memory.pop(normalized, None)
                return None
            return dict(existing[0])

    def _store(self, key: str, user_id: str, entry: dict[str, Any]) -> None:
        """写回 Redis；失败时写内存。"""
        normalized = self._key(key, user_id)
        if self.redis.set_json(normalized, entry, self.ttl_seconds):
            return
        with self._lock:
            self._memory[normalized] = (
                dict(entry),
                time.monotonic() + self.ttl_seconds,
            )

    def _claim_memory(self, key: str, entry: dict[str, Any]) -> bool:
        """Redis 不可用时的进程内原子占位。"""
        now = time.monotonic()
        with self._lock:
            existing = self._memory.get(key)
            if existing is not None and existing[1] > now:
                return False
            self._memory[key] = (dict(entry), now + self.ttl_seconds)
            return True

    def _key(self, key: str, user_id: str) -> str:
        """生成用户隔离缓存键。"""
        return f"{self.prefix}:idem:{user_id}:{str(key)}"


def _response_snapshot(response: dict[str, Any]) -> dict[str, Any]:
    """裁剪幂等响应快照，避免把超大证据重复写入 Redis。"""
    keys = (
        "question",
        "answer",
        "route",
        "llm_used",
        "llm_status",
        "filters",
        "citations",
        "warnings",
        "session_id",
        "run_id",
        "termination_reason",
        "slots",
        "budget",
        "agent_runs",
    )
    return {key: response.get(key) for key in keys if key in response}


__all__ = ["QueryIdempotencyRegistry"]
