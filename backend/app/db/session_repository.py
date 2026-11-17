"""按用户隔离的 SQLAlchemy 会话仓储（会话/消息/运行记录/状态读写）。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import (
    AgentRun,
    ChatSession,
    Message,
    MessageFeedback,
    MessageIssueReport,
    SessionAgentState,
    SessionFeedbackGuidance,
    SharedMessageSnapshot,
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


class SqlAlchemySessionStore:
    """以单个用户身份访问会话事实表，所有资源条件在 SQL 层生效。

    参数说明：
        engine: SQLAlchemy 引擎。
        user_id: 当前用户编号；所有会话/消息访问都强制绑定该用户。
    """

    def __init__(self, engine: Engine, user_id: str) -> None:
        if not user_id:
            raise ValueError("user_id 不能为空")
        self.engine = engine
        self.user_id = user_id

    # ---------- 会话 ----------

    def create_session(self, title: str | None = None) -> dict:
        """为当前用户创建会话并返回稳定响应结构。"""
        now = utc_now()
        session_id = str(uuid4())
        with Session(self.engine) as db:
            row = ChatSession(
                session_id=session_id,
                user_id=self.user_id,
                title=str(title or "新会话")[:200],
                created_at=now,
                updated_at=now,
            )
            db.add(row)
            db.commit()
        return self.get_session(session_id) or {}

    def list_sessions(self) -> list[dict]:
        """只列出当前用户的会话，并按最近活动时间倒序。"""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(ChatSession)
                .where(ChatSession.user_id == self.user_id)
                .order_by(ChatSession.updated_at.desc())
            )
            return [self._session_dict(row) for row in rows]

    def get_session(self, session_id: str) -> dict | None:
        """读取当前用户拥有的单个会话。"""
        with Session(self.engine) as db:
            row = self._session(db, session_id)
            return self._session_dict(row) if row else None

    def update_session_title(self, session_id: str, title: str) -> dict:
        """更新当前用户会话标题，不存在时抛出 KeyError。"""
        now = utc_now()
        with Session(self.engine) as db:
            row = self._session(db, session_id)
            if row is None:
                raise KeyError(f"session not found: {session_id}")
            row.title = str(title or "新会话")[:200]
            row.updated_at = now
            db.commit()
        return self.get_session(session_id) or {}

    def touch_session(self, session_id: str) -> None:
        """刷新会话最近活动时间（会话列表排序用），失败静默。"""
        try:
            with Session(self.engine) as db:
                row = self._session(db, session_id)
                if row is not None:
                    row.updated_at = utc_now()
                    db.commit()
        except Exception:
            pass

    def delete_session(self, session_id: str) -> bool:
        """删除当前用户会话及依赖数据，跨用户访问返回 False。"""
        with Session(self.engine) as db:
            row = self._session(db, session_id)
            if row is None:
                return False
            db.delete(row)
            db.commit()
            return True

    # ---------- 消息 ----------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict:
        """向会话追加一条消息并返回含 message_id 的记录。"""
        with Session(self.engine) as db:
            row = Message(
                session_id=session_id,
                role=str(role),
                content=str(content),
                message_metadata=dict(metadata or {}),
                created_at=utc_now(),
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            self.touch_session(session_id)
            return self._message_dict(row)

    def list_messages(self, session_id: str) -> list[dict]:
        """列出当前用户会话内的全部消息（按 message_id 升序）。"""
        with Session(self.engine) as db:
            if self._session(db, session_id) is None:
                return []
            rows = db.scalars(
                select(Message)
                .where(Message.session_id == session_id)
                .order_by(Message.message_id.asc())
            )
            return [self._message_dict(row) for row in rows]

    def list_messages_after(self, session_id: str, message_id: int) -> list[dict]:
        """列出消息编号严格大于指定值的消息。"""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(Message)
                .where(
                    Message.session_id == session_id,
                    Message.message_id > int(message_id),
                )
                .order_by(Message.message_id.asc())
            )
            return [self._message_dict(row) for row in rows]

    def list_messages_before(self, session_id: str, message_id: int) -> list[dict]:
        """列出消息编号严格小于指定值的消息。"""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(Message)
                .where(
                    Message.session_id == session_id,
                    Message.message_id < int(message_id),
                )
                .order_by(Message.message_id.asc())
            )
            return [self._message_dict(row) for row in rows]

    def get_message(self, session_id: str, message_id: int) -> dict | None:
        """读取会话内单条消息。"""
        with Session(self.engine) as db:
            if self._session(db, session_id) is None:
                return None
            row = db.scalar(
                select(Message).where(
                    Message.session_id == session_id,
                    Message.message_id == int(message_id),
                )
            )
            return self._message_dict(row) if row else None

    def previous_user_message(
        self,
        session_id: str,
        before_message_id: int | None = None,
    ) -> dict | None:
        """读取指定消息之前最近的一条用户消息。"""
        with Session(self.engine) as db:
            query = (
                select(Message)
                .where(
                    Message.session_id == session_id,
                    Message.role == "user",
                )
                .order_by(Message.message_id.desc())
            )
            if before_message_id is not None:
                query = query.where(Message.message_id < int(before_message_id))
            row = db.scalar(query)
            return self._message_dict(row) if row else None

    def update_message_metadata(
        self,
        session_id: str,
        message_id: int,
        metadata: dict[str, Any],
    ) -> bool:
        """合并更新单条消息元数据。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(Message).where(
                    Message.session_id == session_id,
                    Message.message_id == int(message_id),
                )
            )
            if row is None:
                return False
            merged = dict(row.message_metadata or {})
            merged.update(metadata)
            row.message_metadata = merged
            db.commit()
            return True

    # ---------- Agent 运行记录 ----------

    def start_agent_run(
        self,
        run_id: str,
        session_id: str,
        agent_type: str,
        question: str,
        status: str = "running",
        trace_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict:
        """创建运行记录。"""
        with Session(self.engine) as db:
            row = AgentRun(
                run_id=str(run_id),
                session_id=session_id,
                agent_type=str(agent_type),
                status=str(status),
                question=str(question),
                answer="",
                trace_id=trace_id,
                run_metadata=dict(metadata or {}),
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            self.touch_session(session_id)
            return self._run_dict(row)

    def finish_agent_run(
        self,
        run_id: str,
        status: str,
        answer: str = "",
        evidence_cases: list[dict] | None = None,
        evidence_chunks: list[dict] | None = None,
        images: list[dict] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict:
        """完成运行记录：写入回答、证据与元数据。"""
        with Session(self.engine) as db:
            row = db.get(AgentRun, run_id)
            if row is None:
                return {}
            row.status = str(status)
            row.answer = str(answer)
            evidence = dict(row.evidence or {})
            if evidence_cases:
                evidence["cases"] = list(evidence_cases)
            if evidence_chunks:
                evidence["chunks"] = list(evidence_chunks)
            if images:
                evidence["images"] = list(images)
            row.evidence = evidence
            row.run_metadata = dict(metadata or {})
            row.updated_at = utc_now()
            db.commit()
            db.refresh(row)
            return self._run_dict(row)

    def list_agent_runs(self, session_id: str) -> list[dict]:
        """列出会话内的运行记录（按创建时间倒序）。"""
        with Session(self.engine) as db:
            rows = db.scalars(
                select(AgentRun)
                .where(AgentRun.session_id == session_id)
                .order_by(AgentRun.created_at.desc())
            )
            return [self._run_dict(row) for row in rows]

    def get_agent_run(self, session_id: str, run_id: str) -> dict | None:
        """读取会话内单条运行记录。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(AgentRun).where(
                    AgentRun.session_id == session_id,
                    AgentRun.run_id == str(run_id),
                )
            )
            return self._run_dict(row) if row else None

    def get_agent_run_by_id(self, run_id: str) -> dict | None:
        """按运行编号读取当前用户拥有的运行记录。"""
        with Session(self.engine) as db:
            row = db.get(AgentRun, str(run_id))
            if row is None:
                return None
            if self._session(db, row.session_id) is None:
                return None
            return self._run_dict(row)

    # ---------- 消息级操作：反馈 / 问题上报 / 共享快照 ----------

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

    # ---------- Agent 会话状态（短期记忆） ----------

    def get_agent_state(self, session_id: str, agent_type: str) -> dict | None:
        """读取会话内某 Agent 的持久化状态。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(SessionAgentState).where(
                    SessionAgentState.session_id == session_id,
                    SessionAgentState.agent_type == str(agent_type),
                )
            )
            return dict(row.state or {}) if row else None

    def save_agent_state(self, session_id: str, agent_type: str, state: dict) -> None:
        """保存/覆盖会话内某 Agent 的持久化状态。"""
        with Session(self.engine) as db:
            row = db.scalar(
                select(SessionAgentState).where(
                    SessionAgentState.session_id == session_id,
                    SessionAgentState.agent_type == str(agent_type),
                )
            )
            if row is None:
                row = SessionAgentState(
                    session_id=session_id,
                    agent_type=str(agent_type),
                    state=dict(state or {}),
                    updated_at=utc_now(),
                )
                db.add(row)
            else:
                row.state = dict(state or {})
                row.updated_at = utc_now()
            db.commit()

    # ---------- 内部工具 ----------

    def _session(self, db: Session, session_id: str) -> ChatSession | None:
        """读取会话行并强制校验归属当前用户。"""
        row = db.get(ChatSession, session_id)
        if row is None or str(row.user_id) != self.user_id:
            return None
        return row

    def _session_dict(self, row: ChatSession) -> dict:
        """把会话 ORM 转换为安全字典。"""
        return {
            "session_id": row.session_id,
            "user_id": row.user_id,
            "title": row.title,
            "created_at": _iso(row.created_at),
            "updated_at": _iso(row.updated_at),
        }

    def _message_dict(self, row: Message) -> dict:
        """把消息 ORM 转换为安全字典。"""
        return {
            "message_id": row.message_id,
            "session_id": row.session_id,
            "role": row.role,
            "content": row.content,
            "metadata": dict(row.message_metadata or {}),
            "created_at": _iso(row.created_at),
        }

    def _run_dict(self, row: AgentRun) -> dict:
        """把运行记录 ORM 转换为安全字典。"""
        return {
            "run_id": row.run_id,
            "session_id": row.session_id,
            "agent_type": row.agent_type,
            "status": row.status,
            "question": row.question,
            "answer": row.answer,
            "trace_id": row.trace_id,
            "evidence": dict(row.evidence or {}),
            "metadata": dict(row.run_metadata or {}),
            "created_at": _iso(row.created_at),
            "updated_at": _iso(row.updated_at),
        }
