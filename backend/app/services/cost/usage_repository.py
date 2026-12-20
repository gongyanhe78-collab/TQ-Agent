"""T08 用量明细落库与聚合查询（PostgreSQL）。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from app.db.models import CostQuotaAlert, ModelUsageEvent as UsageRow
from app.observability.metrics import record_usage_write_failure
from app.services.cost.usage_models import CostSummary, ModelUsageEvent, UsageQuery


class UsageRepository:
    """写入与聚合模型用量事件。

    参数说明：
        engine: SQLAlchemy 引擎（与其它仓储共用）。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add_many(self, events: list[ModelUsageEvent]) -> int:
        """批量写入用量事件（尽力而为，失败不抛异常）。

        参数说明：
            events: 用量事件列表。
        返回：
            成功写入条数。
        """
        if not events:
            return 0
        rows = [UsageRow(**event.to_row()) for event in events]
        try:
            with Session(self.engine) as session:
                session.add_all(rows)
                session.commit()
            return len(rows)
        except Exception:  # noqa: BLE001 - 用量落库失败不影响主流程
            record_usage_write_failure()
            return 0

    def add_quota_alert(
        self,
        *,
        user_id: str,
        threshold: int,
        action: str,
        used_tokens: int,
        daily_quota: int,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """写入一条配额阈值告警（尽力而为）。"""
        try:
            with Session(self.engine) as session:
                session.add(
                    CostQuotaAlert(
                        alert_id=str(__import__("uuid").uuid4()),
                        user_id=user_id,
                        threshold=threshold,
                        action=action,
                        used_tokens=used_tokens,
                        daily_quota=daily_quota,
                        detail=detail or {},
                        created_at=datetime.now(UTC),
                    )
                )
                session.commit()
        except Exception:  # noqa: BLE001 - 告警写入失败不影响主流程
            record_usage_write_failure()

    def summarize(self, query: UsageQuery) -> CostSummary:
        """按查询条件聚合用量。

        参数说明：
            query: 聚合条件（用户/组织/时间范围/分组维度）。
        返回：
            CostSummary：总量 + 按维度分组的明细。
        """
        since = query.since or datetime.now(UTC).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        until = query.until or datetime.now(UTC)
        with Session(self.engine) as session:
            group_expr = self._group_expression(query.group_by)
            columns = [
                group_expr.label("group_key"),
                func.coalesce(func.sum(UsageRow.input_tokens + UsageRow.output_tokens), 0).label("tokens"),
                func.coalesce(func.sum(UsageRow.estimated_cost), 0.0).label("cost"),
                func.count().label("calls"),
            ]
            stmt = select(*columns).where(
                UsageRow.created_at >= since,
                UsageRow.created_at <= until,
            )
            if query.user_id:
                stmt = stmt.where(UsageRow.user_id == query.user_id)
            if query.org_id:
                stmt = stmt.where(UsageRow.org_id == query.org_id)
            stmt = stmt.group_by(group_expr).order_by(group_expr)
            rows = session.execute(stmt).all()
            groups = [
                {
                    "key": str(row.group_key or "other"),
                    "tokens": int(row.tokens or 0),
                    "cost": round(float(row.cost or 0.0), 4),
                    "calls": int(row.calls or 0),
                }
                for row in rows
            ]
            total_tokens = sum(int(g["tokens"]) for g in groups)
            total_cost = sum(float(g["cost"]) for g in groups)
            call_count = sum(int(g["calls"]) for g in groups)
            return CostSummary(
                total_tokens=total_tokens,
                total_cost=total_cost,
                call_count=call_count,
                groups=groups,
            )

    @staticmethod
    def _group_expression(group_by: str) -> Any:
        """把聚合维度映射为 SQL 表达式。"""
        mapping = {
            "date": func.date_trunc("day", UsageRow.created_at),
            "model": UsageRow.model,
            "kind": UsageRow.kind,
            "agent": UsageRow.run_id,
            "org": UsageRow.org_id,
            "source": UsageRow.token_source,
        }
        return mapping.get(group_by, func.date_trunc("day", UsageRow.created_at))

    def recent_alerts(self, limit: int = 20) -> list[dict[str, Any]]:
        """返回最近配额阈值告警。"""
        with Session(self.engine) as session:
            rows = session.scalars(
                select(CostQuotaAlert)
                .order_by(CostQuotaAlert.created_at.desc())
                .limit(max(1, min(limit, 200)))
            ).all()
            return [
                {
                    "alert_id": row.alert_id,
                    "user_id": row.user_id,
                    "threshold": row.threshold,
                    "action": row.action,
                    "used_tokens": row.used_tokens,
                    "daily_quota": row.daily_quota,
                    "detail": row.detail or {},
                    "created_at": row.created_at.isoformat() if row.created_at else "",
                }
                for row in rows
            ]

    def day_start(self) -> datetime:
        """返回当日 0 点（用于当日聚合）。"""
        return datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)


__all__ = ["UsageRepository"]
