"""会话仓储的消息反馈、反馈引导与问题上报 Mixin。"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import MessageFeedback, MessageIssueReport, SessionFeedbackGuidance
from app.db.serializers import to_iso as _iso


class SessionFeedbackMixin:
    """消息反馈、临时反馈引导与问题上报方法。"""

    def set_message_feedback(
        self,
        session_id: str,
        message_id: int,
        client_id: str,
        rating: str,
        reason: str = "",
    ) -> dict:
        """按消息和客户端幂等保存互斥反馈；rating=none 时删除反馈及同源临时要求。

        参数说明：
            session_id: 会话编号。
            message_id: 目标助手消息编号。
            client_id: 客户端稳定编号。
            rating: love / needs_improvement / none。
            reason: 需要改进时的原因说明。
        返回：
            保存后的反馈字典。
        抛出：
            KeyError: 消息不存在或不属于当前用户。
        """
        if self.get_message(session_id, message_id) is None:
            raise KeyError(f"message not found: {message_id}")
        now = utc_now()
        rating_value = str(rating or "none")[:24]
        with Session(self.engine) as db:
            if rating_value == "none":
                db.execute(
                    delete(MessageFeedback).where(
                        MessageFeedback.session_id == session_id,
                        MessageFeedback.message_id == int(message_id),
                        MessageFeedback.client_id == client_id,
                    )
                )
                # 取消反馈时，同步删除同源临时反馈要求，避免残留影响后续回答。
                db.execute(
                    delete(SessionFeedbackGuidance).where(
                        SessionFeedbackGuidance.session_id == session_id,
                        SessionFeedbackGuidance.source_message_id == int(message_id),
                        SessionFeedbackGuidance.client_id == client_id,
                    )
                )
            else:
                row = db.scalar(
                    select(MessageFeedback).where(
                        MessageFeedback.session_id == session_id,
                        MessageFeedback.message_id == int(message_id),
                        MessageFeedback.client_id == client_id,
                    )
                )
                if row is None:
                    db.add(
                        MessageFeedback(
                            session_id=session_id,
                            message_id=int(message_id),
                            client_id=client_id,
                            rating=rating_value,
                            reason=str(reason or "")[:1000],
                            created_at=now,
                            updated_at=now,
                        )
                    )
                else:
                    row.rating = rating_value
                    row.reason = str(reason or "")[:1000]
                    row.updated_at = now
                if rating_value != "needs_improvement":
                    # 点赞或切换为其他反馈时，清理同源临时反馈要求。
                    db.execute(
                        delete(SessionFeedbackGuidance).where(
                            SessionFeedbackGuidance.session_id == session_id,
                            SessionFeedbackGuidance.source_message_id == int(message_id),
                            SessionFeedbackGuidance.client_id == client_id,
                        )
                    )
            db.commit()
        return {
            "message_id": int(message_id),
            "rating": rating_value,
            "reason": str(reason or "")[:1000],
        }

    def get_message_feedback(
        self,
        session_id: str,
        message_id: int,
        client_id: str,
    ) -> dict:
        """读取指定客户端对某条消息的反馈状态，用于会话刷新后恢复选中态。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(MessageFeedback).where(
                    MessageFeedback.session_id == session_id,
                    MessageFeedback.message_id == int(message_id),
                    MessageFeedback.client_id == client_id,
                )
            )
        return (
            {"rating": row.rating, "reason": row.reason}
            if row is not None
            else {"rating": "none", "reason": ""}
        )

    def create_feedback_guidance(
        self,
        session_id: str,
        source_message_id: int,
        client_id: str,
        raw_feedback: str,
    ) -> dict:
        """创建或重置当前消息对应的临时反馈归一化任务。

        同源已有任务时先删除再重建（新 guidance_id），确保旧后台任务即使
        晚到也不能覆盖新反馈。
        """
        if self.get_session(session_id) is None:
            raise KeyError(f"session not found: {session_id}")
        now = utc_now()
        with Session(self.engine) as db:
            existing = db.scalar(
                select(SessionFeedbackGuidance).where(
                    SessionFeedbackGuidance.session_id == session_id,
                    SessionFeedbackGuidance.source_message_id == int(source_message_id),
                    SessionFeedbackGuidance.client_id == client_id,
                )
            )
            if existing is not None:
                db.delete(existing)
                # 先冲刷删除，避免同一事务内插入新行触发唯一约束冲突。
                db.flush()
            guidance_id = f"feedback_guidance_{uuid4().hex}"
            db.add(
                SessionFeedbackGuidance(
                    guidance_id=guidance_id,
                    session_id=session_id,
                    source_message_id=int(source_message_id),
                    client_id=client_id,
                    raw_feedback=str(raw_feedback or "")[:1000],
                    status="pending",
                    guidance_prompt="",
                    guidance_type=[],
                    requested_dimensions=[],
                    needs_same_scope_retrieval=False,
                    scope_change=False,
                    confidence=0.0,
                    error="",
                    created_at=now,
                    updated_at=now,
                )
            )
            db.commit()
        return self.get_feedback_guidance(guidance_id) or {
            "guidance_id": guidance_id,
            "status": "pending",
        }

    def get_feedback_guidance(self, guidance_id: str) -> dict | None:
        """读取单条临时反馈要求。"""
        with Session(self.engine) as db:
            row = db.get(SessionFeedbackGuidance, str(guidance_id))
            return self._feedback_guidance_dict(row) if row else None

    def update_feedback_guidance(self, guidance_id: str, result: dict) -> dict | None:
        """写入模型归一化结果，所有字段均来自后端校验后的安全结构。"""
        if not isinstance(result, dict):
            result = {"status": "failed", "error": "归一化结果不是对象"}
        with Session(self.engine) as db:
            row = db.get(SessionFeedbackGuidance, str(guidance_id))
            if row is None:
                return None
            row.status = str(result.get("status") or "failed")[:24]
            row.guidance_prompt = str(result.get("guidance_prompt") or "")[:300]
            row.guidance_type = list(result.get("guidance_type") or [])[:4]
            row.requested_dimensions = list(result.get("requested_dimensions") or [])[:5]
            row.needs_same_scope_retrieval = bool(result.get("needs_same_scope_retrieval"))
            row.scope_change = bool(result.get("scope_change"))
            row.confidence = float(result.get("confidence") or 0)
            row.error = str(result.get("error") or "")[:240]
            row.updated_at = utc_now()
            db.commit()
            db.refresh(row)
            return self._feedback_guidance_dict(row)

    def set_feedback_guidance_status(
        self,
        guidance_id: str,
        status: str,
        error: str = "",
    ) -> dict | None:
        """只更新临时要求状态，避免去重或过期时覆盖已归一化内容。"""
        with Session(self.engine) as db:
            row = db.get(SessionFeedbackGuidance, str(guidance_id))
            if row is None:
                return None
            row.status = str(status)[:24]
            row.error = str(error)[:240]
            row.updated_at = utc_now()
            db.commit()
            db.refresh(row)
            return self._feedback_guidance_dict(row)

    def list_feedback_guidances(
        self,
        session_id: str,
        statuses: tuple[str, ...] = ("active",),
        limit: int = 5,
    ) -> list[dict]:
        """按会话读取临时要求，默认只返回当前有效要求。"""
        safe_limit = max(1, min(int(limit), 5))
        with Session(self.engine) as db:
            rows = db.scalars(
                select(SessionFeedbackGuidance)
                .where(
                    SessionFeedbackGuidance.session_id == session_id,
                    SessionFeedbackGuidance.status.in_(tuple(statuses)),
                )
                .order_by(SessionFeedbackGuidance.updated_at.desc())
                .limit(safe_limit)
            )
            return [self._feedback_guidance_dict(row) for row in rows]

    def expire_old_feedback_guidances(self, session_id: str, keep: int = 5) -> None:
        """只保留最近若干条有效要求，避免会话级 Prompt 无限增长。"""
        safe_keep = max(1, min(int(keep), 5))
        with Session(self.engine) as db:
            rows = list(
                db.scalars(
                    select(SessionFeedbackGuidance)
                    .where(
                        SessionFeedbackGuidance.session_id == session_id,
                        SessionFeedbackGuidance.status == "active",
                    )
                    .order_by(SessionFeedbackGuidance.updated_at.desc())
                )
            )
            for row in rows[safe_keep:]:
                row.status = "expired"
                row.updated_at = utc_now()
            db.commit()

    def add_message_issue(
        self,
        session_id: str,
        message_id: int,
        client_id: str,
        category: str,
        description: str = "",
    ) -> dict:
        """保存问题上报，并返回可追踪的报告编号。"""
        if self.get_message(session_id, message_id) is None:
            raise KeyError(f"message not found: {message_id}")
        report_id = f"issue_{uuid4().hex}"
        with Session(self.engine) as db:
            db.add(
                MessageIssueReport(
                    report_id=report_id,
                    session_id=session_id,
                    message_id=int(message_id),
                    client_id=client_id,
                    category=str(category or "")[:32],
                    description=str(description or "")[:2000],
                    created_at=utc_now(),
                )
            )
            db.commit()
        return {"report_id": report_id, "message_id": int(message_id), "status": "submitted"}

    def _feedback_guidance_dict(self, row: SessionFeedbackGuidance) -> dict:
        """把临时反馈要求 ORM 转换为前端和编排器可用的字典。"""
        return {
            "guidance_id": row.guidance_id,
            "session_id": row.session_id,
            "source_message_id": row.source_message_id,
            "client_id": row.client_id,
            "raw_feedback": row.raw_feedback,
            "status": row.status,
            "guidance_prompt": row.guidance_prompt,
            "guidance_type": list(row.guidance_type or []),
            "requested_dimensions": list(row.requested_dimensions or []),
            "needs_same_scope_retrieval": bool(row.needs_same_scope_retrieval),
            "scope_change": bool(row.scope_change),
            "confidence": float(row.confidence or 0),
            "error": row.error,
            "created_at": _iso(row.created_at),
            "updated_at": _iso(row.updated_at),
        }
