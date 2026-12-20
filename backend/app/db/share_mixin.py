"""会话仓储的公开分享快照 Mixin。"""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import SharedMessageSnapshot
from app.db.serializers import as_utc as _as_utc
from app.db.serializers import to_iso as _iso


class SessionShareMixin:
    """公开分享快照创建、读取、元信息与撤销方法。"""

    def create_shared_snapshot(
        self,
        session_id: str,
        message_id: int,
        question: str,
        answer: str,
        title: str,
        expires_at: datetime | None = None,
    ) -> dict:
        """创建不可变的公开快照，只保存用户可见问题和回答。"""
        token = uuid4().hex + uuid4().hex
        now = utc_now()
        with Session(self.engine) as db:
            db.add(
                SharedMessageSnapshot(
                    token=token,
                    session_id=session_id,
                    message_id=int(message_id),
                    title=str(title or "")[:200],
                    question=str(question or ""),
                    answer=str(answer or ""),
                    created_at=now,
                    expires_at=expires_at,
                    revoked_at=None,
                )
            )
            db.commit()
        return {
            "token": token,
            "title": str(title or "")[:200],
            "created_at": _iso(now),
            "expires_at": _iso(expires_at),
        }

    def get_shared_snapshot(self, token: str) -> dict | None:
        """读取仍有效且未过期的共享快照，不返回原会话内部元数据。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(SharedMessageSnapshot).where(
                    SharedMessageSnapshot.token == str(token),
                    SharedMessageSnapshot.revoked_at.is_(None),
                )
            )
            if row is None:
                return None
            expires_at = _as_utc(row.expires_at)
            if expires_at is not None and expires_at <= utc_now():
                return None
            return {
                "token": row.token,
                "title": row.title,
                "question": row.question,
                "answer": row.answer,
                "created_at": _iso(row.created_at),
                "expires_at": _iso(row.expires_at),
            }

    def shared_snapshot_meta(self, token: str) -> dict | None:
        """返回分享快照的存在状态，用于区分 404 与过期/撤销 403。"""
        with Session(self.engine) as db:
            row = db.get(SharedMessageSnapshot, str(token))
        return (
            {
                "token": row.token,
                "expires_at": _iso(row.expires_at),
                "revoked_at": _iso(row.revoked_at),
            }
            if row is not None
            else None
        )

    def revoke_shared_snapshot(self, session_id: str, message_id: int) -> bool:
        """撤销当前会话内某条消息的公开分享，只允许消息所属会话操作。

        标记 revoked_at 而非物理删除，前端仍能区分 404（不存在）与 403（已撤销）。
        """
        with Session(self.engine) as db:
            if self._session(db, session_id) is None:
                return False
            row = db.scalar(
                select(SharedMessageSnapshot).where(
                    SharedMessageSnapshot.session_id == session_id,
                    SharedMessageSnapshot.message_id == int(message_id),
                    SharedMessageSnapshot.revoked_at.is_(None),
                )
            )
            if row is None:
                return False
            row.revoked_at = utc_now()
            db.commit()
            return True
