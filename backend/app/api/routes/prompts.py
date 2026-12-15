"""管理员 Prompt 版本管理接口（阶段7，全部 admin 保护）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import ServicesDep
from app.observability.audit import record_audit
from app.security.rbac import AdminUserDep

router = APIRouter(prefix="/api/admin/prompts", tags=["admin-prompts"])


class PromptPublishRequest(BaseModel):
    """发布新版本请求。"""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=20000)
    params: dict[str, Any] = Field(default_factory=dict)


class PromptRollbackRequest(BaseModel):
    """回滚请求。"""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)


class PromptAbRequest(BaseModel):
    """设置 A/B 比例请求。"""

    model_config = ConfigDict(extra="forbid")

    ab_split: float | None = Field(default=None, ge=0.0, le=1.0)
    b_version: int | None = Field(default=None, ge=1)


def _registry(services: Any) -> Any:
    """从服务容器读取 PromptRegistry。"""
    registry = getattr(services, "prompt_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Prompt 版本库未就绪")
    return registry


@router.get("")
def list_prompts(
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """列出全部模板名与版本数。"""
    registry = _registry(services)
    names = registry.list_names()
    items = []
    for name in names:
        versions = registry.versions(name)
        enabled = next((v for v in versions if v.get("enabled")), None)
        items.append({
            "name": name,
            "version_count": len(versions),
            "enabled_version": enabled.get("version") if enabled else None,
            "ab_split": enabled.get("ab_split") if enabled else None,
            "ab_b_version": enabled.get("ab_b_version") if enabled else None,
        })
    return {"items": items, "total": len(items)}


@router.get("/{name}")
def prompt_versions(
    name: str,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """返回某模板全部版本。"""
    registry = _registry(services)
    versions = registry.versions(name)
    if not versions:
        raise HTTPException(status_code=404, detail="模板不存在")
    return {"name": name, "versions": versions}


@router.post("/{name}/versions")
def publish_prompt(
    name: str,
    payload: PromptPublishRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """发布新版本并置为启用。"""
    registry = _registry(services)
    published = registry.publish_prompt(
        name,
        payload.content,
        params=payload.params,
        created_by=str(admin.get("user_id")),
    )
    record_audit(
        getattr(services, "audit_repository", None),
        action="publish_prompt",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="prompt",
        target_id=f"{name}:{published.get('version')}",
    )
    return {"prompt": published}


@router.post("/{name}/rollback")
def rollback_prompt(
    name: str,
    payload: PromptRollbackRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """回滚到指定版本。"""
    registry = _registry(services)
    rolled = registry.rollback_prompt(name, payload.version)
    if rolled is None:
        raise HTTPException(status_code=404, detail="版本不存在")
    record_audit(
        getattr(services, "audit_repository", None),
        action="rollback_prompt",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="prompt",
        target_id=f"{name}:{payload.version}",
    )
    return {"prompt": rolled}


@router.patch("/{name}/ab")
def set_ab_split(
    name: str,
    payload: PromptAbRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """设置当前启用版本的 A/B 比例（B 版流量比例 0~1）。"""
    registry = _registry(services)
    updated = registry.repository.set_ab_split(
        name,
        payload.ab_split,
        b_version=payload.b_version,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="模板不存在或未启用版本")
    record_audit(
        getattr(services, "audit_repository", None),
        action="set_ab_split",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="prompt",
        target_id=name,
        detail={"ab_split": payload.ab_split, "b_version": payload.b_version},
    )
    return {"prompt": updated}
