"""角色权限控制：角色常量与 FastAPI 依赖。

阶段4（RBAC）：让 users.role 字段真正生效。普通用户默认 user，
管理员 admin 可访问 /api/admin/* 管理接口。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, status

from app.api.dependencies import CurrentUserDep

ROLE_USER = "user"
ROLE_ADMIN = "admin"
ROLE_SUPER_ADMIN = "super_admin"


def require_role(*roles: str) -> Any:
    """构造只允许指定角色访问的 FastAPI 依赖。

    参数说明：
        roles: 允许访问的角色集合（如 (ROLE_ADMIN,)）。
    返回：
        依赖函数；当前用户角色不在集合内时抛 403。
    """
    allowed = set(roles)

    def checker(user: CurrentUserDep) -> dict[str, Any]:
        """校验当前用户角色是否允许访问。"""
        if str(user.get("role") or ROLE_USER) not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="权限不足：需要管理员角色",
            )
        return user

    return checker


AdminUserDep = Annotated[dict[str, Any], Depends(require_role(ROLE_ADMIN, ROLE_SUPER_ADMIN))]

__all__ = [
    "AdminUserDep",
    "ROLE_ADMIN",
    "ROLE_SUPER_ADMIN",
    "ROLE_USER",
    "require_role",
]
