"""Prompt 版本库的 SQLAlchemy 仓储（阶段7）。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import Engine, asc, func, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import PromptTemplate


class PromptRepository:
    """读写 prompt_templates 表。

    参数说明：
        engine: SQLAlchemy 引擎。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def list_names(self) -> list[str]:
        """返回全部模板名（去重排序）。"""
        with Session(self.engine) as session:
            rows = session.execute(
                select(PromptTemplate.name).distinct().order_by(asc(PromptTemplate.name))
            ).scalars().all()
            return list(rows)

    def get(self, name: str, version: int | None = None) -> dict[str, Any] | None:
        """按版本取模板；版本为空时取启用版本。"""
        with Session(self.engine) as session:
            stmt = select(PromptTemplate).where(PromptTemplate.name == name)
            if version is not None:
                stmt = stmt.where(PromptTemplate.version == version)
            else:
                stmt = stmt.where(PromptTemplate.enabled.is_(True))
            row = session.execute(stmt.order_by(asc(PromptTemplate.version))).scalars().first()
            return self._row_dict(row) if row else None

    def versions(self, name: str) -> list[dict[str, Any]]:
        """返回某模板的全部版本（新→旧）。"""
        with Session(self.engine) as session:
            rows = session.execute(
                select(PromptTemplate)
                .where(PromptTemplate.name == name)
                .order_by(PromptTemplate.version.desc())
            ).scalars().all()
            return [self._row_dict(row) for row in rows]

    def publish(
        self,
        *,
        name: str,
        content: str,
        params: dict[str, Any] | None = None,
        created_by: str | None = None,
        ab_split: float | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """发布新版本并置为启用（旧启用版本取消启用）。"""
        with Session(self.engine) as session:
            old = session.execute(
                select(PromptTemplate).where(PromptTemplate.name == name, PromptTemplate.enabled.is_(True))
            ).scalars().first()
            if old is not None:
                old.enabled = False
            max_version = session.execute(
                select(func.max(PromptTemplate.version)).where(PromptTemplate.name == name)
            ).scalar() or 0
            row = PromptTemplate(
                name=name,
                version=int(max_version) + 1,
                content=content,
                params=params or {},
                enabled=True,
                ab_split=ab_split,
                created_by=created_by,
                created_at=now or utc_now(),
            )
            session.add(row)
            session.commit()
            return self._row_dict(row)

    def rollback(self, name: str, version: int) -> dict[str, Any] | None:
        """回滚到指定版本（该版本置为启用，其它版本取消启用）。"""
        with Session(self.engine) as session:
            target = session.execute(
                select(PromptTemplate).where(PromptTemplate.name == name, PromptTemplate.version == version)
            ).scalars().first()
            if target is None:
                return None
            for row in session.execute(
                select(PromptTemplate).where(PromptTemplate.name == name)
            ).scalars().all():
                row.enabled = False
            target.enabled = True
            session.commit()
            return self._row_dict(target)

    def set_ab_split(self, name: str, ab_split: float | None) -> dict[str, Any] | None:
        """设置某模板的 A/B 比例（作用到当前启用版本）。"""
        with Session(self.engine) as session:
            row = session.execute(
                select(PromptTemplate).where(PromptTemplate.name == name, PromptTemplate.enabled.is_(True))
            ).scalars().first()
            if row is None:
                return None
            row.ab_split = ab_split
            session.commit()
            return self._row_dict(row)

    def seed_if_missing(self, entries: list[dict[str, Any]], now: datetime | None = None) -> int:
        """批量写入缺失的模板（每个 name 只写首个版本）。返回写入条数。"""
        written = 0
        with Session(self.engine) as session:
            for entry in entries:
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                exists = session.execute(
                    select(PromptTemplate).where(PromptTemplate.name == name)
                ).scalars().first()
                if exists is not None:
                    continue
                session.add(
                    PromptTemplate(
                        name=name,
                        version=1,
                        content=str(entry.get("content") or ""),
                        params=entry.get("params") or {},
                        enabled=True,
                        ab_split=None,
                        created_by=str(entry.get("created_by") or "") or None,
                        created_at=now or utc_now(),
                    )
                )
                written += 1
            session.commit()
        return written

    @staticmethod
    def _row_dict(row: PromptTemplate) -> dict[str, Any]:
        """把模板行转换为对外字典。"""
        return {
            "name": row.name,
            "version": row.version,
            "content": row.content,
            "params": row.params or {},
            "enabled": bool(row.enabled),
            "ab_split": float(row.ab_split) if row.ab_split is not None else None,
            "created_by": row.created_by,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }
