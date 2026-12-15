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

    def set_ab_split(
        self,
        name: str,
        ab_split: float | None,
        b_version: int | None = None,
    ) -> dict[str, Any] | None:
        """设置某模板的 A/B 比例与 B 版版本号（作用到当前启用版本）。

        参数说明：
            name: 模板名。
            ab_split: B 版流量比例（0~1）；传 None 表示清除 A/B（同时清除 b_version）。
            b_version: B 桶流量使用的版本号；必须为已存在版本；为空时若 ab_split
                非空则抛出 ValueError（A/B 必须指定 B 版）。
        """
        with Session(self.engine) as session:
            row = session.execute(
                select(PromptTemplate).where(PromptTemplate.name == name, PromptTemplate.enabled.is_(True))
            ).scalars().first()
            if row is None:
                return None
            if ab_split is None or float(ab_split) <= 0:
                # 关闭 A/B（全量 A）：同时清掉 B 版本号；0 比例无需 b_version。
                row.ab_split = None if ab_split is None else float(ab_split)
                row.ab_b_version = None
                session.commit()
                return self._row_dict(row)
            if b_version is None:
                raise ValueError("启用 A/B 时必须指定 b_version（B 版版本号）")
            target = session.execute(
                select(PromptTemplate).where(
                    PromptTemplate.name == name,
                    PromptTemplate.version == b_version,
                )
            ).scalars().first()
            if target is None:
                raise ValueError(f"B 版版本号不存在: {name}:{b_version}")
            row.ab_split = ab_split
            row.ab_b_version = b_version
            session.commit()
            return self._row_dict(row)

    def get_ab_prompt(self, name: str, bucket: str) -> dict[str, Any] | None:
        """按 A/B 桶取模板：A 桶取当前启用版本，B 桶取 ab_b_version 版本。

        参数说明：
            name: 模板名。
            bucket: "A" 或 "B"。
        返回：
            对应版本模板字典；启用版本不存在返回 None；B 桶未配置 b_version 返回 None。
        """
        enabled = self.get(name)
        if enabled is None:
            return None
        if bucket != "B":
            return enabled
        b_version = enabled.get("ab_b_version")
        if b_version is None:
            return None
        b_row = self.get(name, version=int(b_version))
        return b_row if b_row is not None else enabled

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
            "ab_b_version": row.ab_b_version,
            "created_by": row.created_by,
            "created_at": row.created_at.isoformat() if row.created_at else "",
        }
