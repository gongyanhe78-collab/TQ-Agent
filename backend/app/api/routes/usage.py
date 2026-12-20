"""T08 成本与配额可观测 API：用户额度卡片与管理员成本看板。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.api.dependencies import CurrentUserDep, ServicesDep
from app.security.rbac import AdminUserDep
from app.services.cost.usage_models import UsageQuery

router = APIRouter(tags=["cost"])


@router.get("/api/me/usage")
def my_usage(services: ServicesDep, user: CurrentUserDep) -> dict[str, Any]:
    """返回当前用户的剩余额度、今日消耗与近 7 日用量趋势（额度卡片数据源）。

    参数说明：
        services: 服务容器（读取 quota_service）。
        user: 当前登录用户（CurrentUserDep 校验）。
    返回：
        {"quota": {...}, "today": {...}, "trend": {...}}。
    """
    quota_service = getattr(services, "quota_service", None)
    if quota_service is None:
        raise HTTPException(status_code=503, detail="用量服务未就绪")
    return quota_service.my_usage(str(user.get("user_id") or "anonymous"))


@router.get("/api/admin/cost")
def admin_cost(
    services: ServicesDep,
    admin: AdminUserDep,
    group_by: str = Query("date", pattern="^(date|model|kind|agent|org|source)$"),
    days: int = Query(7, ge=1, le=90),
) -> dict[str, Any]:
    """返回按日期/模型/Agent/组织聚合的成本明细与最近配额告警（管理员成本看板）。

    参数说明：
        services: 服务容器（读取 quota_service）。
        admin: 当前管理员（AdminUserDep 校验，非 admin 403）。
        group_by: 聚合维度（date/model/kind/agent/org/source）。
        days: 统计最近 N 天（默认 7，上限 90）。
    返回：
        {"summary": {...}, "recent_alerts": [...]}。
    """
    quota_service = getattr(services, "quota_service", None)
    if quota_service is None:
        raise HTTPException(status_code=503, detail="用量服务未就绪")
    since = datetime.now(UTC) - timedelta(days=days)
    query = UsageQuery(since=since, group_by=group_by)
    return quota_service.admin_cost(query)


__all__ = ["router"]
