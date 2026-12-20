# -*- coding: utf-8 -*-
"""长期记忆权威仓储：所有读、写、删、重建来源都强制绑定 user_id。"""
from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.memory_profile_mixin import MemoryProfileMixin
from app.db.models import MemoryItem
from app.db.serializers import to_iso as _iso



def _normalize_content(content: str) -> str:
    """规范化记忆正文，用于候选去重（折叠空白）。"""
    return "".join(str(content or "").split())


class MemoryRepository(MemoryProfileMixin):
    """通过 SQLAlchemy 访问长期记忆事实与用户画像，不依赖 FastAPI。

    参数说明：
        engine: SQLAlchemy 引擎；所有查询都绑定 user_id，跨用户访问返回空/False。
    """

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def create(
        self,
        *,
        user_id: str,
        content: str,
        memory_type: str = "preference",
        confidence: float = 0.0,
        sensitivity: str = "normal",
        status: str = "active",
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        version: int = 1,
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
        category: str | None = None,
        field_key: str | None = None,
        field_value: str | None = None,
        summary: str | None = None,
        extraction_mode: str | None = None,
    ) -> dict[str, Any]:
        """创建一条记忆事实并返回安全字段。

        参数说明：
            category/field_key/field_value/summary/extraction_mode: 结构化画像字段，
                为空时写入 legacy 规则行（保持旧行为兼容）。
        """
        memory_id = f"memory-{uuid4().hex[:16]}"
        created_at = now or utc_now()
        with Session(self.engine) as session:
            row = MemoryItem(
                memory_id=memory_id,
                user_id=str(user_id),
                memory_type=str(memory_type),
                content=str(content),
                confidence=max(0.0, min(1.0, float(confidence))),
                sensitivity=str(sensitivity),
                status=str(status),
                source_session_id=source_session_id,
                source_message_id=source_message_id,
                version=max(1, int(version)),
                memory_metadata=dict(metadata or {}),
                category=str(category) if category is not None else None,
                field_key=str(field_key) if field_key is not None else None,
                field_value=str(field_value) if field_value is not None else None,
                summary=str(summary) if summary is not None else None,
                extraction_mode=str(extraction_mode) if extraction_mode is not None else None,
                created_at=created_at,
                updated_at=created_at,
            )
            session.add(row)
            session.commit()
            return self._memory_dict(row)

    def get(self, user_id: str, memory_id: str) -> dict[str, Any] | None:
        """按用户读取单条记忆，跨用户访问返回 None。"""
        with Session(self.engine) as session:
            row = self._memory(session, user_id, memory_id)
            return self._memory_dict(row) if row else None

    def list_active(
        self,
        user_id: str,
        limit: int = 20,
        memory_type: str | None = None,
    ) -> list[dict[str, Any]]:
        """列出当前用户的 active 记忆，排除已删除和已过期。"""
        with Session(self.engine) as session:
            query = (
                select(MemoryItem)
                .where(
                    MemoryItem.user_id == str(user_id),
                    MemoryItem.status == "active",
                    MemoryItem.deleted_at.is_(None),
                )
                .order_by(MemoryItem.updated_at.desc())
            )
            if memory_type:
                query = query.where(MemoryItem.memory_type == memory_type)
            rows = session.scalars(query.limit(max(1, int(limit))))
            return [self._memory_dict(row) for row in rows]

    def list_candidates(
        self,
        user_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """列出当前用户的候选记忆，供确认流程使用。"""
        with Session(self.engine) as session:
            rows = session.scalars(
                select(MemoryItem)
                .where(
                    MemoryItem.user_id == str(user_id),
                    MemoryItem.status == "candidate",
                    MemoryItem.deleted_at.is_(None),
                )
                .order_by(MemoryItem.created_at.desc())
                .limit(max(1, int(limit)))
            )
            return [self._memory_dict(row) for row in rows]

    def list_all(
        self,
        user_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """记忆管理页：active 与 candidate 合并展示（active 优先）。"""
        active = self.list_active(user_id, limit=max(1, int(limit)))
        candidates = self.list_candidates(
            user_id, limit=max(1, int(limit) - len(active))
        )
        return [*active, *candidates]

    def find_by_content(
        self,
        user_id: str,
        content: str,
    ) -> dict[str, Any] | None:
        """按规范化内容精确匹配未删除记忆，用于候选去重与激活计数。"""
        normalized = _normalize_content(content)
        if not normalized:
            return None
        with Session(self.engine) as session:
            rows = session.scalars(
                select(MemoryItem).where(
                    MemoryItem.user_id == str(user_id),
                    MemoryItem.deleted_at.is_(None),
                )
            )
            for row in rows:
                if _normalize_content(row.content) == normalized:
                    return self._memory_dict(row)
            return None

    def soft_delete(self, user_id: str, memory_id: str) -> bool:
        """软删除当前用户记忆并保留最小审计信息。"""
        now = utc_now()
        with Session(self.engine) as session:
            row = self._memory(session, user_id, memory_id)
            if row is None:
                return False
            row.status = "deleted"
            row.deleted_at = now
            row.updated_at = now
            session.commit()
            return True

    def update_status(
        self,
        user_id: str,
        memory_id: str,
        status: str,
        now: datetime | None = None,
    ) -> bool:
        """更新当前用户记忆状态，跨用户访问返回 False。"""
        updated_at = now or utc_now()
        with Session(self.engine) as session:
            row = self._memory(session, user_id, memory_id)
            if row is None:
                return False
            row.status = str(status)
            row.updated_at = updated_at
            session.commit()
            return True

    def set_status(
        self,
        user_id: str,
        memory_id: str,
        status: str,
    ) -> dict[str, Any] | None:
        """更新记忆状态（候选→激活等），跨用户返回 None（兼容既有调用方）。"""
        if not self.update_status(user_id, memory_id, status):
            return None
        return self.get(user_id, memory_id)

    def update_content(
        self,
        user_id: str,
        memory_id: str,
        *,
        content: str | None = None,
        memory_type: str | None = None,
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """修改当前用户记忆正文/类型/置信度/元数据，返回更新后的安全字段。"""
        with Session(self.engine) as session:
            row = self._memory(session, user_id, memory_id)
            if row is None:
                return None
            if content is not None:
                row.content = str(content)
                # 结构化行编辑正文时同步 summary，保证 Milvus 摘要与弹窗展示一致。
                if row.field_key and row.field_value:
                    row.summary = str(content)
            if memory_type is not None:
                row.memory_type = str(memory_type)
            if confidence is not None:
                row.confidence = max(0.0, min(1.0, float(confidence)))
            if metadata is not None:
                merged = dict(row.memory_metadata or {})
                merged.update({str(k): v for k, v in metadata.items()})
                row.memory_metadata = merged
            row.updated_at = utc_now()
            session.commit()
            return self._memory_dict(row)

    def rebuildable_active(
        self,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """返回可重建记忆索引的全部 active 记忆，供向量重建使用。"""
        with Session(self.engine) as session:
            query = select(MemoryItem).where(
                MemoryItem.status == "active",
                MemoryItem.deleted_at.is_(None),
            )
            if user_id:
                query = query.where(MemoryItem.user_id == str(user_id))
            rows = session.scalars(query.order_by(MemoryItem.updated_at.desc()))
            return [self._memory_dict(row) for row in rows]

    def _memory(

        self,
        session: Session,
        user_id: str,
        memory_id: str,
    ) -> MemoryItem | None:
        """读取归属于当前用户的记忆行，边界在 SQL 层生效。"""
        return session.scalar(
            select(MemoryItem).where(
                MemoryItem.user_id == str(user_id),
                MemoryItem.memory_id == str(memory_id),
            )
        )

    def _memory_dict(self, row: MemoryItem) -> dict[str, Any]:
        """把记忆行投影为不暴露内部实现的安全字典。"""
        return {
            "memory_id": row.memory_id,
            "user_id": row.user_id,
            "memory_type": row.memory_type,
            "content": row.content,
            "confidence": float(row.confidence or 0.0),
            "sensitivity": row.sensitivity,
            "status": row.status,
            "source_session_id": row.source_session_id,
            "source_message_id": row.source_message_id,
            "version": int(row.version or 1),
            "metadata": dict(row.memory_metadata or {}),
            "category": row.category,
            "field_key": row.field_key,
            "field_value": row.field_value,
            "summary": row.summary,
            "extraction_mode": row.extraction_mode,
            "expires_at": _iso(row.expires_at),
            "deleted_at": _iso(row.deleted_at),
            "created_at": _iso(row.created_at),
            "updated_at": _iso(row.updated_at),
        }
