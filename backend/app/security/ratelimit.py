"""按用户的 Redis 固定窗口限流器（阶段5）。

窗口按分钟固定：每个 (user_id, 分钟窗口) 一个计数键，INCR+EXPIRE 原子，
超过 RATE_LIMIT_PER_MINUTE 后拒绝并返回 429。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.observability.metrics import record_rate_limit_reject


class RateLimitExceeded(Exception):
    """限流拒绝：携带原因供上层返回 429。"""


class RateLimiter:
    """基于 Redis 的固定窗口限流。

    参数说明：
        redis_client: RedisClient 降级封装。
        limit_per_minute: 每分钟允许的最大请求数。
        enabled: 是否启用；关闭时直接放行。
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        limit_per_minute: int = 30,
        enabled: bool = True,
    ) -> None:
        self.redis_client = redis_client
        self.limit_per_minute = max(1, int(limit_per_minute))
        self.enabled = bool(enabled)

    def _window_key(self, user_id: str) -> str:
        """生成当前分钟窗口的 Redis 键。"""
        minute = datetime.now(UTC).strftime("%Y%m%d%H%M")
        return f"risk:ratelimit:{user_id}:{minute}"

    def check(self, user_id: str) -> dict[str, Any]:
        """尝试消费一次配额；超限抛 RateLimitExceeded。

        参数说明：
            user_id: 用户编号。
        返回：
            {"allowed": bool, "remaining": int, "limit": int}。
        """
        if not self.enabled or self.redis_client is None:
            return {"allowed": True, "remaining": self.limit_per_minute, "limit": self.limit_per_minute}
        count = self.redis_client.incr(self._window_key(user_id), ttl_seconds=70)
        remaining = max(0, self.limit_per_minute - count)
        if count > self.limit_per_minute:
            record_rate_limit_reject("per_minute")
            raise RateLimitExceeded("请求过于频繁，请稍后再试")
        return {"allowed": True, "remaining": remaining, "limit": self.limit_per_minute}


__all__ = ["RateLimitExceeded", "RateLimiter"]
