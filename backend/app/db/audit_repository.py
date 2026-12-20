"""审计日志与用户管理的 SQLAlchemy 仓储（阶段4）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Engine, asc, desc, func, select
from sqlalchemy.orm import Session

from app.db.models import AuditLog, User


class AuditRepository:
    """写入与查询审计日志。

    参数说明：
        engine: SQLAlchemy 引擎（与其它仓储共用）。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add(
        self,
        *,
        audit_id: str,
        user_id: str | None,
        action: str,
        target_type: str | None = None,
        target_id: str | None = None,
        detail: dict[str, Any] | None = None,
        request_id: str | None = None,
        trace_id: str | None = None,
        ip: str | None = None,
        now: datetime | None = None,
    ) -> None:
        """写入一条审计日志；失败不抛业务异常（审计可降级丢弃）。"""
        from app.db.base import utc_now

        try:
            with Session(self.engine) as session:
                session.add(
                    AuditLog(
                        audit_id=audit_id,
                        user_id=user_id,
                        action=action,
                        target_type=target_type,
                        target_id=target_id,
                        detail=detail or {},
                        request_id=request_id,
                        trace_id=trace_id,
                        ip=ip,
                        created_at=now or utc_now(),
                    )
                )
                session.commit()
        except Exception:  # noqa: BLE001 - 审计写入失败不应影响主流程
            return

    def search(
        self,
        *,
        user_id: str | None = None,
        action: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """分页查询审计日志。

        参数说明：
            user_id: 按用户过滤（可选）。
            action: 按操作类型过滤（可选）。
            limit/offset: 分页参数。
        返回：
            {"items": [...], "total": int}。
        """
        with Session(self.engine) as session:
            count_stmt = select(func.count()).select_from(AuditLog)
            stmt = select(AuditLog)
            if user_id:
                stmt = stmt.where(AuditLog.user_id == user_id)
                count_stmt = count_stmt.where(AuditLog.user_id == user_id)
            if action:
                stmt = stmt.where(AuditLog.action == action)
                count_stmt = count_stmt.where(AuditLog.action == action)
            total = session.scalar(count_stmt) or 0
            rows = session.scalars(
                stmt.order_by(desc(AuditLog.created_at)).limit(limit).offset(offset)
            ).all()
            return {
                "items": [self._row_dict(row) for row in rows],
                "total": int(total),
            }

    @staticmethod
    def _row_dict(row: AuditLog) -> dict[str, Any]:
        """把审计行转换为对外安全字典。"""
        return {
            "audit_id": row.audit_id,
            "user_id": row.user_id,
            "action": row.action,
            "target_type": row.target_type,
            "target_id": row.target_id,
            "detail": row.detail or {},
            "request_id": row.request_id,
            "trace_id": row.trace_id,
            "ip": row.ip,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }


class UserAdminRepository:
    """管理员用户管理（列表/改角色/改状态）。"""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def list_users(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        keyword: str | None = None,
    ) -> dict[str, Any]:
        """分页用户列表（不含密码哈希）。"""
        with Session(self.engine) as session:
            count_stmt = select(func.count()).select_from(User)
            stmt = select(User)
            if keyword:
                stmt = stmt.where(User.username.ilike(f"%{keyword}%"))
                count_stmt = count_stmt.where(User.username.ilike(f"%{keyword}%"))
            total = session.scalar(count_stmt) or 0
            rows = session.scalars(stmt.order_by(asc(User.created_at)).limit(limit).offset(offset)).all()
            return {
                "items": [self._user_dict(row) for row in rows],
                "total": int(total),
            }

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """按编号读取用户安全信息。"""
        with Session(self.engine) as session:
            row = session.get(User, user_id)
            return self._user_dict(row) if row else None

    def update_role(self, user_id: str, role: str) -> dict[str, Any] | None:
        """更新用户角色。"""
        with Session(self.engine) as session:
            row = session.get(User, user_id)
            if row is None:
                return None
            row.role = role
            session.commit()
            return self._user_dict(row)

    def update_status(self, user_id: str, status: str) -> dict[str, Any] | None:
        """更新用户状态（active/disabled）。"""
        with Session(self.engine) as session:
            row = session.get(User, user_id)
            if row is None:
                return None
            row.status = status
            session.commit()
            return self._user_dict(row)

    @staticmethod
    def _user_dict(row: User) -> dict[str, Any]:
        """把用户行转换为不含密码哈希的安全字典。"""
        return {
            "user_id": row.user_id,
            "username": row.username,
            "role": row.role,
            "status": row.status,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }
