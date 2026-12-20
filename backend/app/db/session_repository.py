"""按用户隔离的 SQLAlchemy 会话仓储（会话/消息/运行记录/状态读写）。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.db.base import utc_now
from app.db.models import AgentRun, ChatSession, Message, SessionAgentState
from app.db.serializers import to_iso as _iso

from .feedback_mixin import SessionFeedbackMixin
from .share_mixin import SessionShareMixin


class SqlAlchemySessionStore(SessionFeedbackMixin, SessionShareMixin):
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
