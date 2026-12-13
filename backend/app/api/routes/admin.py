"""管理员接口：用户管理、评测趋势、记忆治理、审计日志（全部 admin 保护）。

阶段4：配合 RBAC 的 require_role，只有 admin/super_admin 可访问。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import ServicesDep
from app.observability.audit import record_audit
from app.security.rbac import ROLE_ADMIN, ROLE_SUPER_ADMIN, ROLE_USER, AdminUserDep

router = APIRouter(prefix="/api/admin", tags=["admin"])


class UserRoleRequest(BaseModel):
    """修改用户角色请求。"""

    model_config = ConfigDict(extra="forbid")

    role: str = Field(pattern=f"^({ROLE_USER}|{ROLE_ADMIN}|{ROLE_SUPER_ADMIN})$")


class UserStatusRequest(BaseModel):
    """修改用户状态请求。"""

    model_config = ConfigDict(extra="forbid")

    status: str = Field(pattern="^(active|disabled)$")


def _audit_repo(services: Any) -> Any:
    """从服务容器读取审计仓储。"""
    return getattr(services, "audit_repository", None)


@router.get("/users")
def list_users(
    services: ServicesDep,
    admin: AdminUserDep,
    keyword: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """分页用户列表（不含密码哈希）。"""
    repo = getattr(services, "user_admin_repository", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="用户管理服务未就绪")
    return repo.list_users(limit=limit, offset=offset, keyword=keyword)


@router.patch("/users/{user_id}/role")
def update_user_role(
    user_id: str,
    payload: UserRoleRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """修改用户角色并写审计日志。"""
    repo = getattr(services, "user_admin_repository", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="用户管理服务未就绪")
    result = repo.update_role(user_id, payload.role)
    if result is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    record_audit(
        _audit_repo(services),
        action="update_role",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="user",
        target_id=user_id,
        detail={"from": None, "to": payload.role},
    )
    return {"user": result}


@router.patch("/users/{user_id}/status")
def update_user_status(
    user_id: str,
    payload: UserStatusRequest,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """启用/禁用用户并写审计日志。"""
    repo = getattr(services, "user_admin_repository", None)
    if repo is None:
        raise HTTPException(status_code=503, detail="用户管理服务未就绪")
    result = repo.update_status(user_id, payload.status)
    if result is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    record_audit(
        _audit_repo(services),
        action="update_status",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="user",
        target_id=user_id,
        detail={"to": payload.status},
    )
    return {"user": result}


@router.get("/evals/trends")
def eval_trends(
    services: ServicesDep,
    admin: AdminUserDep,
    limit: int = Query(default=50, ge=1, le=500),
) -> dict[str, Any]:
    """读取评测趋势（docs/evals/trends/*.jsonl 最近 limit 条）。"""
    project_root = getattr(services.settings, "project_root", None)
    if project_root is None:
        raise HTTPException(status_code=503, detail="项目根目录未就绪")
    trend_dir = Path(project_root) / "docs" / "evals" / "trends"
    records: list[dict[str, Any]] = []
    for trend_file in sorted(trend_dir.glob("*.jsonl"), reverse=True):
        for line in trend_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    records.sort(key=lambda item: str(item.get("recorded_at", "")), reverse=True)
    return {"items": records[:limit], "total": len(records)}


@router.get("/audit-logs")
def audit_logs(
    services: ServicesDep,
    admin: AdminUserDep,
    user_id: str | None = Query(default=None),
    action: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """分页查询审计日志。"""
    repo = _audit_repo(services)
    if repo is None:
        raise HTTPException(status_code=503, detail="审计服务未就绪")
    return repo.search(user_id=user_id, action=action, limit=limit, offset=offset)


@router.get("/memories")
def list_all_memories(
    services: ServicesDep,
    admin: AdminUserDep,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """列出所有用户的长期记忆画像（user_profiles），用于记忆治理。"""
    engine = getattr(services, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="数据服务未就绪")
    from app.db.models import UserProfile
    from sqlalchemy import asc, func, select
    from sqlalchemy.orm import Session

    with Session(engine) as session:
        total = session.scalar(select(func.count()).select_from(UserProfile)) or 0
        rows = session.scalars(
            select(UserProfile).order_by(asc(UserProfile.updated_at)).limit(limit).offset(offset)
        ).all()
        items = [
            {
                "user_id": row.user_id,
                "display_name": row.display_name,
                "preferences": row.preferences or {},
                "profile_version": row.profile_version,
                "updated_at": row.updated_at.isoformat() if row.updated_at else "",
            }
            for row in rows
        ]
    return {"items": items, "total": int(total)}


@router.delete("/memories/{user_id}")
def delete_user_memories(
    user_id: str,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """清空指定用户的长期记忆画像（user_profiles 行删除）。"""
    engine = getattr(services, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="数据服务未就绪")
    from app.db.models import UserProfile
    from sqlalchemy.orm import Session

    deleted = False
    with Session(engine) as session:
        row = session.get(UserProfile, user_id)
        if row is not None:
            session.delete(row)
            session.commit()
            deleted = True
    if not deleted:
        raise HTTPException(status_code=404, detail="该用户无记忆画像")
    record_audit(
        _audit_repo(services),
        action="delete_memory",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="user_profile",
        target_id=user_id,
        detail={"scope": "profile"},
    )
    return {"ok": True}
