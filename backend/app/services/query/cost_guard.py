"""按用户的每日 token 成本配额守卫（阶段5）。

以 Redis 计数键记录当日消耗 token，超过 TOKEN_QUOTA_DAILY_PER_USER 后
按 COST_OVER_LIMIT_ACTION 拒绝（429）或降级放行（返回 quota_warning）。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from app.observability.metrics import record_cost_quota_reject


class CostQuotaExceeded(Exception):
    """成本配额超限：携带原因供上层返回 429。"""


class CostGuard:
    """按用户每日 token 配额守卫。

    参数说明：
        redis_client: RedisClient 降级封装。
        daily_quota: 每日 token 配额上限。
        over_limit_action: "reject" 拒绝（429）或 "downgrade" 降级放行。
        enabled: 是否启用；关闭时直接放行。
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        daily_quota: int = 200000,
        over_limit_action: str = "downgrade",
        enabled: bool = True,
    ) -> None:
        self.redis_client = redis_client
        self.daily_quota = max(1, int(daily_quota))
        self.over_limit_action = str(over_limit_action or "downgrade").lower()
        self.enabled = bool(enabled)

    def _day_key(self, user_id: str) -> str:
        """生成当日计数的 Redis 键。"""
        day = datetime.now(UTC).strftime("%Y%m%d")
        return f"risk:cost:{user_id}:{day}"

    def usage_today(self, user_id: str) -> int:
        """返回当日已消耗 token 数。"""
        if not self.enabled or self.redis_client is None:
            return 0
        value = self.redis_client.get_json(self._day_key(user_id))
        return int(value or 0)

    def check_quota(self, user_id: str) -> dict[str, Any]:
        """查询配额状态；已超限按策略抛异常或返回降级标记。

        参数说明：
            user_id: 用户编号。
        返回：
            {"over_limit": bool, "used": int, "limit": int, "downgrade": bool}。
        """
        used = self.usage_today(user_id)
        over = used >= self.daily_quota
        downgrade = False
        if over:
            if self.over_limit_action == "reject":
                record_cost_quota_reject("daily_token")
                raise CostQuotaExceeded("今日 token 配额已用尽，请明天再试")
            downgrade = True
        return {
            "over_limit": over,
            "used": used,
            "limit": self.daily_quota,
            "downgrade": downgrade,
        }

    def record_usage(self, user_id: str, input_tokens: int, output_tokens: int) -> None:
        """把一次请求的 token 用量累加到当日计数（尽力而为）。"""
        if not self.enabled or self.redis_client is None:
            return
        total = max(0, int(input_tokens or 0)) + max(0, int(output_tokens or 0))
        if total <= 0:
            return
        self.redis_client.incrby(self._day_key(user_id), total)


__all__ = ["CostGuard", "CostQuotaExceeded"]
