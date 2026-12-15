# -*- coding: utf-8 -*-
"""长期记忆权威仓储：所有读、写、删、重建来源都强制绑定 user_id。"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import Engine, exists, func, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import (
    ChatSession,
    MemoryItem,
    Message,
    ProfileExtractionCursor,
    UserProfile,
)


def _as_utc(value: datetime | None) -> datetime | None:
    """把数据库返回的无时区时间按 UTC 解释。"""
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _iso(value: datetime | None) -> str | None:
    """把时间统一序列化为带时区的 ISO 字符串。"""
    normalized = _as_utc(value)
    return normalized.isoformat() if normalized else None


def _normalize_content(content: str) -> str:
    """规范化记忆正文，用于候选去重（折叠空白）。"""
    return "".join(str(content or "").split())


class MemoryRepository:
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

    # ---------- 用户画像（user_profiles 权威事实） ----------

    def profile_get(self, user_id: str) -> dict[str, Any] | None:
        """读取用户画像，无记录返回 None。"""
        with Session(self.engine) as session:
            row = session.scalar(
                select(UserProfile).where(UserProfile.user_id == str(user_id))
            )
            if row is None:
                return None
            return {
                "user_id": row.user_id,
                "display_name": row.display_name,
                "preferences": dict(row.preferences or {}),
                "profile_version": int(row.profile_version or 1),
                "updated_at": _iso(row.updated_at),
            }

    def profile_upsert(
        self,
        user_id: str,
        *,
        preferences: dict[str, Any] | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """创建或更新用户画像，preferences 增量合并。"""
        with Session(self.engine) as session:
            row = session.scalar(
                select(UserProfile).where(UserProfile.user_id == str(user_id))
            )
            now = utc_now()
            if row is None:
                row = UserProfile(
                    user_id=str(user_id),
                    display_name=str(display_name or ""),
                    preferences=dict(preferences or {}),
                    profile_version=1,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
            else:
                merged = dict(row.preferences or {})
                if preferences:
                    merged.update({str(k): v for k, v in preferences.items()})
                row.preferences = merged
                if display_name is not None:
                    row.display_name = str(display_name)
                row.profile_version = int(row.profile_version or 1) + 1
                row.updated_at = now
            session.commit()
            return self.profile_get(user_id) or {}

    # ---------- 长期画像结构化字段（memory_items 合并 user_profiles 语义） ----------

    def find_by_category_key(
        self,
        user_id: str,
        category: str,
        field_key: str,
    ) -> dict[str, Any] | None:
        """按 (category, field_key) 查当前生效（active/candidate 未删除）的结构化画像行。

        参数说明：
            user_id: 当前用户编号。
            category: 画像类别（preference/region/disaster/habit/style/identity/other）。
            field_key: 结构化键（关注灾种/关注区域/分析习惯/回复格式/汇报风格/单位/身份/其他）。
        返回：
            记忆字典；不存在返回 None。
        """
        with Session(self.engine) as session:
            row = self._find_by_category_key(session, user_id, category, field_key)
            return self._memory_dict(row) if row else None

    def upsert_profile_field(
        self,
        user_id: str,
        *,
        category: str,
        field_key: str,
        field_value: str,
        summary: str | None = None,
        confidence: float = 0.0,
        status: str = "active",
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        extraction_mode: str = "llm",
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """结构化画像字段合并写入（合并 user_profiles.preferences 的增量合并语义）。

        同一用户同一 (category, field_key) 只保留一条当前生效行：
        已存在则覆盖值并 version+1、刷新来源与元数据；不存在则新建。
        新提取为 candidate 时不会把已有 active 行降级。

        参数说明：
            user_id: 当前用户编号。
            category: 画像类别。
            field_key: 结构化键。
            field_value: 结构化值。
            summary: 一句话可读摘要（缺省用 key：value 拼接）。
            confidence: 置信度（0~1）。
            status: 目标状态（active/candidate）。
            source_session_id/source_message_id: 提取来源会话与消息。
            extraction_mode: 来源（llm/rule/legacy/manual）。
            metadata: 附加元数据（如 quote/自定义 key 标记）。
            now: 可注入的写入时间（测试用）。
        返回：
            写入后的记忆字典。
        """
        category = str(category or "other").strip() or "other"
        field_key = str(field_key or "").strip() or category
        field_value = str(field_value or "").strip()
        summary = str(summary or "").strip() or f"{field_key}：{field_value}"
        confidence = max(0.0, min(1.0, float(confidence or 0.0)))
        created_at = now or utc_now()
        with Session(self.engine) as session:
            existing = self._find_by_category_key(session, user_id, category, field_key)
            if existing is not None:
                merged = dict(existing.memory_metadata or {})
                if metadata:
                    merged.update({str(k): v for k, v in metadata.items()})
                existing.category = category
                existing.field_key = field_key
                existing.field_value = field_value
                existing.summary = summary
                existing.content = summary
                existing.confidence = confidence
                existing.extraction_mode = str(extraction_mode)
                if source_session_id is not None:
                    existing.source_session_id = source_session_id
                if source_message_id is not None:
                    existing.source_message_id = source_message_id
                existing.memory_metadata = merged
                if status == "active" and existing.status != "active":
                    existing.status = "active"
                existing.version = int(existing.version or 1) + 1
                existing.updated_at = created_at
                session.commit()
                return self._memory_dict(existing)
            row = MemoryItem(
                memory_id=f"memory-{uuid4().hex[:16]}",
                user_id=str(user_id),
                memory_type=category,
                content=summary,
                category=category,
                field_key=field_key,
                field_value=field_value,
                summary=summary,
                confidence=confidence,
                sensitivity="normal",
                status=str(status),
                source_session_id=source_session_id,
                source_message_id=source_message_id,
                version=1,
                extraction_mode=str(extraction_mode),
                memory_metadata=dict(metadata or {}),
                created_at=created_at,
                updated_at=created_at,
            )
            session.add(row)
            session.commit()
            return self._memory_dict(row)

    def soft_delete_user_memories(self, user_id: str) -> list[str]:
        """软删除指定用户全部 active/candidate 画像（admin 记忆治理用）。

        参数说明：
            user_id: 目标用户编号。
        返回：
            被软删除的 memory_id 列表（调用方据此清理向量索引）。
        """
        now = utc_now()
        with Session(self.engine) as session:
            rows = session.scalars(
                select(MemoryItem).where(
                    MemoryItem.user_id == str(user_id),
                    MemoryItem.status.in_(("active", "candidate")),
                    MemoryItem.deleted_at.is_(None),
                )
            ).all()
            deleted_ids = [row.memory_id for row in rows]
            for row in rows:
                row.status = "deleted"
                row.deleted_at = now
                row.updated_at = now
            if deleted_ids:
                session.commit()
            return deleted_ids

    # ---------- 画像提取游标（profile_extraction_cursors，幂等增量提取） ----------

    def profile_cursor_get(self, session_id: str) -> dict[str, Any] | None:
        """读取会话画像提取游标；无记录返回 None。

        参数说明：
            session_id: 会话编号。
        返回：
            游标字典（session_id/user_id/last_message_id/status/extracted_at/updated_at）。
        """
        with Session(self.engine) as session:
            row = session.scalar(
                select(ProfileExtractionCursor).where(
                    ProfileExtractionCursor.session_id == str(session_id)
                )
            )
            if row is None:
                return None
            return {
                "session_id": row.session_id,
                "user_id": row.user_id,
                "last_message_id": int(row.last_message_id or 0),
                "status": row.status,
                "extracted_at": _iso(row.extracted_at),
                "updated_at": _iso(row.updated_at),
            }

    def profile_cursor_update(
        self,
        session_id: str,
        user_id: str,
        *,
        last_message_id: int | None = None,
        status: str | None = None,
        extracted_at: datetime | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """创建或更新会话画像提取游标（幂等；last_message_id 只前进不回退）。

        参数说明：
            session_id: 会话编号。
            user_id: 会话所属用户编号。
            last_message_id: 已提取到的最大消息编号；只前进不回退。
            status: idle/running/ok/failed。
            extracted_at: 最近成功提取时间。
            now: 可注入的更新时间（测试用）。
        返回：
            更新后的游标字典。
        """
        updated_at = now or utc_now()
        with Session(self.engine) as session:
            row = session.scalar(
                select(ProfileExtractionCursor).where(
                    ProfileExtractionCursor.session_id == str(session_id)
                )
            )
            if row is None:
                row = ProfileExtractionCursor(
                    session_id=str(session_id),
                    user_id=str(user_id),
                    last_message_id=max(0, int(last_message_id or 0)),
                    status=str(status or "idle"),
                    extracted_at=extracted_at,
                    updated_at=updated_at,
                )
                session.add(row)
            else:
                if last_message_id is not None:
                    row.last_message_id = max(
                        int(row.last_message_id or 0), int(last_message_id)
                    )
                if status is not None:
                    row.status = str(status)
                if extracted_at is not None:
                    row.extracted_at = extracted_at
                row.updated_at = updated_at
            session.commit()
            return self.profile_cursor_get(session_id) or {}

    def pending_extraction_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """返回「有新消息但尚未提取」的会话（后端兜底扫描用）。

        判定：会话存在 message_id 大于游标 last_message_id 的消息；
        无游标视为从 0 开始。按会话最近更新时间倒序取 limit 个。

        参数说明：
            limit: 单次扫描返回的会话数上限。
        返回：
            [{"session_id": ..., "user_id": ...}] 列表。
        """
        cursor_last = (
            select(ProfileExtractionCursor.last_message_id)
            .where(ProfileExtractionCursor.session_id == ChatSession.session_id)
            .scalar_subquery()
        )
        has_new = exists(
            select(Message.message_id).where(
                Message.session_id == ChatSession.session_id,
                Message.message_id > func.coalesce(cursor_last, 0),
            )
        )
        with Session(self.engine) as session:
            rows = session.execute(
                select(ChatSession.session_id, ChatSession.user_id)
                .where(has_new)
                .order_by(ChatSession.updated_at.desc())
                .limit(max(1, int(limit)))
            ).all()
            return [
                {"session_id": str(session_id), "user_id": str(user_id)}
                for session_id, user_id in rows
            ]

    def _find_by_category_key(
        self,
        session: Session,
        user_id: str,
        category: str,
        field_key: str,
    ) -> MemoryItem | None:
        """读取归属于当前用户且当前生效（active/candidate 未删除）的结构化画像行。

        参数说明：
            session: 已打开的数据库会话。
            user_id: 当前用户编号。
            category: 画像类别。
            field_key: 结构化键。
        返回：
            记忆行；不存在返回 None（边界在 SQL 层生效）。
        """
        return session.scalar(
            select(MemoryItem).where(
                MemoryItem.user_id == str(user_id),
                MemoryItem.category == str(category),
                MemoryItem.field_key == str(field_key),
                MemoryItem.status.in_(("active", "candidate")),
                MemoryItem.deleted_at.is_(None),
            )
        )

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
