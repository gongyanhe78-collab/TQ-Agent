"""管理员动态配置接口（阶段8：灰度发布）：GET/PUT/DELETE /api/admin/configs。

说明：
- 全部 admin 保护（AdminUserDep）；
- PUT 实时调整灰度规则（weight=1.0 一键全量切新，weight=0 或空 variants 全量旧）；
- DELETE 一键回退到静态默认；
- 变更写审计日志，供管理员后台审计页查看。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import ServicesDep
from app.observability.audit import record_audit
from app.security.rbac import AdminUserDep

router = APIRouter(prefix="/api/admin/configs", tags=["admin-configs"])


class ConfigUpsertRequest(BaseModel):
    """更新灰度规则请求体。"""

    model_config = ConfigDict(extra="forbid")

    rule: dict[str, Any] = Field(default_factory=dict)


def _config_service(services: Any) -> Any:
    """从服务容器读取动态配置服务。"""
    service = getattr(services, "config_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="动态配置服务未就绪")
    return service


@router.get("")
def list_configs(
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """列出全部动态配置及当前解析结果。"""
    return _config_service(services).list_configs()


@router.put("/{key}")
def upsert_config(
    key: str,
    payload: ConfigUpsertRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """新增/更新配置（实时调整灰度比例），写审计。"""
    service = _config_service(services)
    try:
        row = service.upsert(key, payload.rule, updated_by=str(admin.get("user_id")))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    record_audit(
        getattr(services, "audit_repository", None),
        action="update_config",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="config",
        target_id=key,
        detail={"version": row.get("version")},
    )
    return {"config": row}


@router.delete("/{key}")
def delete_config(
    key: str,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """删除配置（一键回退到静态默认），写审计。"""
    service = _config_service(services)
    if not service.delete(key):
        raise HTTPException(status_code=404, detail="配置不存在")
    record_audit(
        getattr(services, "audit_repository", None),
        action="delete_config",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="config",
        target_id=key,
    )
    return {"ok": True}


__all__ = ["router"]