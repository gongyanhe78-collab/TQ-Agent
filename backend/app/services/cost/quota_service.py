"""T08 配额状态聚合与 80%/100% 阈值告警。"""

from __future__ import annotations

from typing import Any

from app.observability.metrics import record_cost_threshold
from app.services.cost.usage_models import CostSummary, QuotaStatus, UsageQuery


class QuotaService:
    """把 CostGuard 实时配额与用量明细聚合结合，提供用户侧剩余额度。

    参数说明：
        cost_guard: CostGuard 实例（当日 token 计数权威来源）。
        repository: UsageRepository 实例（阈值告警写入）。
    """

    def __init__(self, cost_guard: Any, repository: Any | None = None) -> None:
        self.cost_guard = cost_guard
        self.repository = repository

    def quota_status(self, user_id: str) -> QuotaStatus:
        """返回用户当日配额状态（剩余额度、已用比例、超限标记）。

        参数说明：
            user_id: 用户编号。
        返回：
            QuotaStatus 对象。
        """
        used = 0
        limit = 0
        if self.cost_guard is not None:
            used = int(self.cost_guard.usage_today(user_id) or 0)
            limit = int(getattr(self.cost_guard, "daily_quota", 0) or 0)
        if limit <= 0:
            limit = 200000
        ratio = used / limit if limit else 0.0
        over = used >= limit
        downgrade = False
        if over and self.cost_guard is not None:
            action = str(getattr(self.cost_guard, "over_limit_action", "downgrade") or "")
            downgrade = action != "reject"
        self._check_threshold(user_id, used, limit, over)
        return QuotaStatus(
            user_id=user_id,
            used_tokens=used,
            daily_quota=limit,
            remaining_tokens=max(0, limit - used),
            ratio=ratio,
            over_limit=over,
            downgrade=downgrade,
        )

    def _check_threshold(self, user_id: str, used: int, limit: int, over: bool) -> None:
        """触发 80%/100% 阈值告警（指标 + 写库，幂等由调用频率控制）。"""
        if limit <= 0:
            return
        ratio = used / limit
        for threshold, action in ((0.8, "warn"), (1.0, "over_limit")):
            if ratio >= threshold:
                record_cost_threshold(int(threshold * 100), action)
                if self.repository is not None:
                    self.repository.add_quota_alert(
                        user_id=user_id,
                        threshold=int(threshold * 100),
                        action=action,
                        used_tokens=used,
                        daily_quota=limit,
                        detail={"ratio": round(ratio, 4)},
                    )

    def my_usage(self, user_id: str) -> dict[str, Any]:
        """返回 /api/me/usage 载荷：配额状态 + 今日用量聚合 + 近 7 日趋势。

        参数说明：
            user_id: 用户编号。
        返回：
            {"quota": QuotaStatus.to_dict(), "today": CostSummary.to_dict(),
             "trend": CostSummary.to_dict(), "recent_alerts": [...]}。
        """
        quota = self.quota_status(user_id)
        today_query = UsageQuery(user_id=user_id, group_by="date")
        trend_query = UsageQuery(
            user_id=user_id,
            since=self._recent_start(days=7),
            group_by="date",
        )
        today = self.repository.summarize(today_query) if self.repository else CostSummary(0, 0.0, 0)
        trend = self.repository.summarize(trend_query) if self.repository else CostSummary(0, 0.0, 0)
        return {
            "quota": quota.to_dict(),
            "today": self._summary_dict(today),
            "trend": self._summary_dict(trend),
        }

    def admin_cost(self, query: UsageQuery) -> dict[str, Any]:
        """返回 /api/admin/cost 载荷：按维度聚合 + 最近告警。

        参数说明：
            query: 聚合查询条件。
        返回：
            {"summary": CostSummary.to_dict(), "recent_alerts": [...]}。
        """
        summary = self.repository.summarize(query) if self.repository else CostSummary(0, 0.0, 0)
        alerts = self.repository.recent_alerts() if self.repository else []
        return {"summary": self._summary_dict(summary), "recent_alerts": alerts}

    @staticmethod
    def _summary_dict(summary: Any) -> dict[str, Any]:
        """把聚合结果转换为对外字典（兼容仓储替身直接返回 dict）。"""
        return summary.to_dict() if hasattr(summary, "to_dict") else dict(summary)

    @staticmethod
    def _recent_start(days: int) -> Any:
        """返回 N 天前的起始时间。"""
        from datetime import UTC, datetime, timedelta

        return datetime.now(UTC) - timedelta(days=days)


__all__ = ["QuotaService"]
