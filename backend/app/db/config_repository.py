"""动态配置仓储（阶段8：灰度发布）：读写 app_configs 表。"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Engine, asc, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import AppConfig


class ConfigRepository:
    """读写动态配置项。

    参数说明：
        engine: SQLAlchemy 引擎（与其它仓储共用）。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def list_all(self) -> list[dict[str, Any]]:
        """返回全部动态配置项（按 key 升序）。"""
        with Session(self.engine) as session:
            rows = session.execute(
                select(AppConfig).order_by(asc(AppConfig.key))
            ).scalars().all()
            return [self._row_dict(row) for row in rows]

    def get(self, key: str) -> dict[str, Any] | None:
        """按 key 读取配置；不存在返回 None。"""
        with Session(self.engine) as session:
            row = session.get(AppConfig, key)
            return self._row_dict(row) if row else None

    def upsert(
        self,
        key: str,
        rule: dict[str, Any],
        updated_by: str | None = None,
        now=None,
    ) -> dict[str, Any]:
        """新增或更新配置项；更新时 version 自增，便于按版本追踪变更。"""
        from sqlalchemy import func

        now_value = now or utc_now()
        with Session(self.engine) as session:
            row = session.get(AppConfig, key)
            if row is None:
                row = AppConfig(
                    key=key,
                    rule=rule,
                    version=1,
                    updated_by=updated_by,
                    updated_at=now_value,
                )
                session.add(row)
            else:
                max_version = (
                    session.execute(
                        select(func.max(AppConfig.version)).where(AppConfig.key == key)
                    ).scalar()
                    or 0
                )
                row.rule = rule
                row.version = int(max_version) + 1
                row.updated_by = updated_by
                row.updated_at = now_value
            session.commit()
            return self._row_dict(row)

    def delete(self, key: str) -> bool:
        """删除配置项（回退到静态默认）；返回是否真的删除了。"""
        with Session(self.engine) as session:
            row = session.get(AppConfig, key)
            if row is None:
                return False
            session.delete(row)
            session.commit()
            return True

    @staticmethod
    def _row_dict(row: AppConfig) -> dict[str, Any]:
        """把配置行转换为对外字典。"""
        return {
            "key": row.key,
            "rule": row.rule or {},
            "version": int(row.version or 1),
            "updated_by": row.updated_by,
            "updated_at": row.updated_at.isoformat() if row.updated_at else "",
        }


__all__ = ["ConfigRepository"]