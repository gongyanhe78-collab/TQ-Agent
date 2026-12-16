"""管理员接口：用户管理、评测趋势、记忆治理、审计日志（全部 admin 保护）。

阶段4：配合 RBAC 的 require_role，只有 admin/super_admin 可访问。
"""

from __future__ import annotations

import json
from datetime import datetime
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
    """读取评测趋势：优先读 eval_runs 库，库不可用/为空时回退 docs/evals/trends/*.jsonl。

    说明：评测流程容器化后，评测报告/趋势写库（eval_runs），本接口以库为
    主数据源；表未建、查库异常或库为空时回退旧文件路径，保证过渡期页面不空。
    """
    engine = getattr(services, "engine", None)
    if engine is not None:
        try:
            from app.repositories.eval_repository import list_recent

            records = list_recent(engine, limit=limit)
            if records:
                return {"items": records, "total": len(records)}
        except Exception:  # noqa: BLE001 - 表未建/库异常时回退文件
            pass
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
    """按用户聚合展示长期记忆画像（memory_items 结构化事实，替代 user_profiles）。

    memory_items 已合并 user_profiles 成为唯一画像事实表：每用户聚合
    preferences={field_key: field_value 最新值}、profile_version=MAX(version)、
    updated_at=MAX、memory_count=条数；只展示有 active/candidate 画像的用户。

    参数说明：
        services: 服务容器，读取 SQLAlchemy 引擎。
        admin: 管理员身份（RBAC 校验）。
        limit/offset: 分页参数。
    """
    engine = getattr(services, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="数据服务未就绪")
    from app.db.models import MemoryItem, User
    from sqlalchemy import desc, func, select
    from sqlalchemy.orm import Session

    active_status = ("active", "candidate")
    with Session(engine) as session:
        total = session.scalar(
            select(func.count(func.distinct(MemoryItem.user_id))).where(
                MemoryItem.status.in_(active_status),
                MemoryItem.deleted_at.is_(None),
            )
        ) or 0
        rows = session.execute(
            select(
                MemoryItem.user_id,
                func.max(MemoryItem.updated_at).label("updated_at"),
                func.max(MemoryItem.version).label("profile_version"),
                func.count(MemoryItem.memory_id).label("memory_count"),
            )
            .where(
                MemoryItem.status.in_(active_status),
                MemoryItem.deleted_at.is_(None),
            )
            .group_by(MemoryItem.user_id)
            .order_by(desc(func.max(MemoryItem.updated_at)))
            .limit(limit)
            .offset(offset)
        ).all()
        user_ids = [str(row.user_id) for row in rows]
        detail_rows: list[Any] = []
        if user_ids:
            detail_rows = list(
                session.scalars(
                    select(MemoryItem).where(
                        MemoryItem.user_id.in_(user_ids),
                        MemoryItem.status.in_(active_status),
                        MemoryItem.deleted_at.is_(None),
                    )
                ).all()
            )
        usernames: dict[str, str] = {}
        if user_ids:
            user_rows = session.execute(
                select(User.user_id, User.username).where(User.user_id.in_(user_ids))
            ).all()
            usernames = {str(uid): str(uname) for uid, uname in user_rows}
    # 内存聚合：preferences 只保留同 key 最新值（按 updated_at 倒序取首个）。
    detail_rows.sort(key=lambda item: item.updated_at or datetime.min, reverse=True)
    per_user: dict[str, dict[str, Any]] = {}
    for item in detail_rows:
        user_id = str(item.user_id)
        entry = per_user.setdefault(
            user_id, {"preferences": {}, "version": 0, "count": 0, "updated_at": None}
        )
        entry["count"] = int(entry.get("count") or 0) + 1
        key = str(item.field_key or item.memory_type or "").strip()
        value = str(item.field_value or item.content or "").strip()
        if key and value and key not in (entry.get("preferences") or {}):
            entry["preferences"][key] = value
        entry["version"] = max(int(entry.get("version") or 0), int(item.version or 1))
        item_time = item.updated_at
        if entry.get("updated_at") is None or item_time > entry["updated_at"]:
            entry["updated_at"] = item_time
    items = []
    for row in rows:
        user_id = str(row.user_id)
        entry = per_user.get(user_id) or {}
        username = usernames.get(user_id, "")
        items.append({
            "user_id": user_id,
            "username": username,
            "display_name": username,
            "preferences": entry.get("preferences") or {},
            "profile_version": int(entry.get("version") or row.profile_version or 1),
            "updated_at": (
                (entry.get("updated_at") or row.updated_at).isoformat()
                if (entry.get("updated_at") or row.updated_at)
                else ""
            ),
            "memory_count": int(entry.get("count") or row.memory_count or 0),
        })
    return {"items": items, "total": int(total)}


@router.delete("/memories/{user_id}")
def delete_user_memories(
    user_id: str,
    request: Request,
    services: ServicesDep,
    admin: AdminUserDep,
) -> dict[str, Any]:
    """清空指定用户的长期记忆画像（软删全部 active/candidate，联动向量与缓存）。"""
    service_factory = getattr(services, "memory_service_for", None)
    if service_factory is None:
        raise HTTPException(status_code=503, detail="记忆服务未就绪")
    result = service_factory(user_id).delete_all_for_user(user_id)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="该用户无记忆画像")
    record_audit(
        _audit_repo(services),
        action="delete_memory",
        user_id=str(admin.get("user_id")),
        request=request,
        target_type="memory_items",
        target_id=user_id,
        detail={"scope": "all", "deleted": int(result.get("deleted") or 0)},
    )
    return {"ok": True}
