"""管理员指标摘要接口：从 Prometheus/Alertmanager 聚合总览卡片数据（管理员后台配套）。

设计要点（对应 DEV-DOC/2026-12-14-管理员后台页面设计文档.md §5.1）：
- 全部 admin 保护（AdminUserDep），浏览器不直连 Prometheus（避免 CORS/暴露）；
- 对固定 PromQL 集做即时查询（qps / error_5xx_rate / p95 / p99 / tokens_24h / memory_hit_rate），
  活动告警数来自 Alertmanager /api/v2/alerts?active=true；
- 请求失败：该字段 null 且置 degraded=true（监控暂不可用），绝不抛 500；
- 查询成功但无样本（如无 5xx 流量）：字段 null（前端显示「—」），但不视为降级。
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException

from app.api.dependencies import ServicesDep
from app.security.rbac import AdminUserDep

router = APIRouter(prefix="/api/admin/metrics", tags=["admin-metrics"])

# 固定 PromQL 集（指标名与标签见 app/observability/metrics.py）。
_PROMQL: dict[str, str] = {
    "qps": "sum(rate(app_requests_total[5m]))",
    "error_5xx_rate": (
        'sum(rate(app_requests_total{status="5xx"}[5m]))'
        " / (sum(rate(app_requests_total[5m])) + 1e-9)"
    ),
    "p95": (
        "histogram_quantile(0.95, "
        "sum(rate(app_request_duration_seconds_bucket[5m])) by (le))"
    ),
    "p99": (
        "histogram_quantile(0.99, "
        "sum(rate(app_request_duration_seconds_bucket[5m])) by (le))"
    ),
    "tokens_24h": "sum(increase(app_model_tokens_total[24h]))",
    "memory_hit_rate": (
        'sum(increase(app_memory_hits_total{result="hit"}[24h]))'
        " / (sum(increase(app_memory_hits_total[24h])) + 1e-9)"
    ),
}

_REQUEST_TIMEOUT_SECONDS = 3.0


def _query_prometheus(base_url: str, promql: str) -> tuple[float | None, bool]:
    """对 Prometheus 做一次即时查询，返回首个样本数值与是否查询成功。

    参数说明：
        base_url: Prometheus 根地址（如 http://prometheus:9090）。
        promql: PromQL 表达式。
    返回：
        (数值, 是否成功)；请求失败/非 success 返回 (None, False)；
        查询成功但无样本（如无 5xx 流量）返回 (None, True)，字段显示「—」但不降级。
    """
    query_url = (
        f"{base_url.rstrip('/')}/api/v1/query?query={urllib.parse.quote(promql)}"
    )
    try:
        with urllib.request.urlopen(query_url, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - 外部监控不可用按降级处理
        return None, False
    if payload.get("status") != "success":
        return None, False
    result = (payload.get("data") or {}).get("result") or []
    if not result:
        return None, True
    value = result[0].get("value") if isinstance(result[0], dict) else None
    if not value or len(value) < 2:
        return None, True
    try:
        return float(value[1]), True
    except (TypeError, ValueError):
        return None, True


def _count_active_alerts(base_url: str) -> int | None:
    """统计 Alertmanager 活动告警数；不可用返回 None（降级）。"""
    url = f"{base_url.rstrip('/')}/api/v2/alerts?active=true"
    try:
        with urllib.request.urlopen(url, timeout=_REQUEST_TIMEOUT_SECONDS) as resp:
            alerts = json.loads(resp.read().decode("utf-8"))
    except Exception:  # noqa: BLE001 - 外部监控不可用按降级处理
        return None
    return len(alerts) if isinstance(alerts, list) else None


@router.get("/summary")
def metrics_summary(
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """聚合 Prometheus/Alertmanager 指标，返回管理员总览卡片数据。

    参数说明：
        services: 服务容器（读取 settings.prometheus_url / alertmanager_url）。
        admin: 当前管理员（AdminUserDep 校验，非 admin 403）。
    返回：
        {"items": {qps, error_5xx_rate, p95, p99, tokens_24h, memory_hit_rate,
                   active_alerts}, "degraded": bool, "updated_at": iso}；
        请求失败字段为 null 且 degraded=true；无样本字段为 null 但不降级。
    """
    settings = getattr(services, "settings", None)
    if settings is None:
        raise HTTPException(status_code=503, detail="配置未就绪")
    prometheus_url = str(getattr(settings, "prometheus_url", "") or "")
    alertmanager_url = str(getattr(settings, "alertmanager_url", "") or "")

    items: dict[str, Any] = {}
    degraded = False
    for key, promql in _PROMQL.items():
        value, ok = (
            _query_prometheus(prometheus_url, promql) if prometheus_url else (None, False)
        )
        items[key] = value
        if not ok:
            degraded = True

    alerts = _count_active_alerts(alertmanager_url) if alertmanager_url else None
    items["active_alerts"] = alerts
    if alerts is None:
        degraded = True

    return {
        "items": items,
        "degraded": degraded,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


__all__ = ["router", "_PROMQL", "_query_prometheus", "_count_active_alerts"]