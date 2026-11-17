"""P3 重新生成单元测试：版本组解析、原问题恢复、SSE done 载荷与元数据落库。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from langchain_core.messages import AIMessage

from app.agents.supervisor import AgentBudget, SupervisorAgent
from app.agents.supervisor.agent import _compact_done_payload
from app.core.config import Settings
from app.db.base import Base
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore
from app.services.query.models import QueryFilters, RetrievalResult
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _budget() -> AgentBudget:
    """构造宽松预算，避免测试中途触发预算终止。"""
    return AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20)


class _FakeQa:
    """模拟 QuestionAnswerAgent，返回固定响应。"""

    def answer(self, question: str, filters=None, top_k: int = 10) -> dict:
        return {
            "question": question,
            "answer": "确定性合成答案",
            "route": "structured_cases",
            "llm_used": False,
            "llm_status": "ok",
            "filters": QueryFilters().to_dict(),
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [],
            "counts": None,
            "delegation_replies": [],
            "matched_cases": [],
            "forecast_summary": {},
            "forecast_tips": [],
        }


class _FakePersistence:
    """最小会话持久化桩：pending 消息在 flush_turn 时真正落 PG，便于校验元数据。"""

    def __init__(self, store: SqlAlchemySessionStore) -> None:
        self.store = store
        self.pending: list[tuple[str, str, dict | None]] = []
        self.flush_turn_calls = 0

    @property
    def session_store_for(self):
        """返回绑定同一仓储的工厂（忽略传入 user_id）。"""
        return lambda uid: self.store

    @staticmethod
    def _json_safe(value):
        """把 MagicMock 等不可序列化对象转为字符串，仅测试桩使用。"""
        import json

        try:
            json.dumps(value)
            return value
        except TypeError:
            if isinstance(value, dict):
                return {k: _FakePersistence._json_safe(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_FakePersistence._json_safe(v) for v in value]
            if isinstance(value, tuple):
                return [_FakePersistence._json_safe(v) for v in value]
            return str(value)

    def pending_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: dict | None = None,
    ) -> bool:
        """记录待落库消息（元数据先做 JSON 净化）。"""
        safe_metadata = (
            {k: self._json_safe(v) for k, v in metadata.items()}
            if metadata
            else metadata
        )
        self.pending.append((role, content, safe_metadata))
        return True

    def pending_agent_run(self, **kwargs) -> bool:
        """记录运行（测试不校验）。"""
        self.pending.append(("run", kwargs.get("run_id"), None))
        return True

    def flush_turn(self, user_id: str, session_id: str) -> dict:
        """落库 pending 消息并返回 assistant message_id。"""
        self.flush_turn_calls += 1
        ids: dict = {}
        for role, content, metadata in self.pending:
            if role == "assistant":
                saved = self.store.add_message(session_id, role, content, metadata)
                ids["assistant_message_id"] = saved["message_id"]
        return ids

    def schedule_flush(self, user_id: str, session_id: str) -> None:
        """测试桩：不启动后台任务。"""


class RegenerateTestCase(unittest.TestCase):
    """重新生成相关逻辑。"""

    def setUp(self) -> None:
        """构造 SQLite 仓储、会话与一条带版本组的助手消息。"""
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        self.user_id = "u-1"
        self.auth.create_user(
            user_id=self.user_id,
            username="alice",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=datetime.now(UTC),
        )
        self.store = SqlAlchemySessionStore(self.engine, self.user_id)
        self.session_id = self.store.create_session("测试会话")["session_id"]
        self.user_message = self.store.add_message(
            self.session_id, "user", "2025年1月山西有几次灾害？"
        )
        self.assistant_message = self.store.add_message(
            self.session_id,
            "assistant",
            "2025年1月共发生 3 次灾害。",
            {
                "version_group_id": f"user-{self.user_message['message_id']}",
                "version": 1,
                "source_user_message_id": self.user_message["message_id"],
            },
        )
        self.persistence = _FakePersistence(self.store)

    def _build_supervisor(self) -> SupervisorAgent:
        """构造 Supervisor（含会话持久化桩与假检索/QA/子 Agent）。"""
        settings = _settings()
        retrieval = MagicMock()
        retrieval.retrieve.return_value = RetrievalResult(
            question="q",
            route="hybrid",
            filters=QueryFilters().to_dict(),
            warnings=[],
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {
            "messages": [AIMessage(content="重新生成的回答内容。")]
        }
        return SupervisorAgent(
            settings,
            retrieval,
            _FakeQa(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            budget=_budget(),
            deep_agent=deep_agent,
            session_persistence=self.persistence,
        )

    def test_resolve_regeneration_restores_original_question(self) -> None:
        """从旧回答解析出原问题、组编号与递增版本号。"""
        supervisor = self._build_supervisor()
        meta = supervisor._resolve_regeneration(
            self.store,
            self.session_id,
            self.assistant_message["message_id"],
            "请更详细",
        )
        self.assertEqual(meta["question"], "2025年1月山西有几次灾害？")
        self.assertEqual(meta["version"], 2)
        self.assertEqual(
            meta["version_group_id"], f"user-{self.user_message['message_id']}"
        )
        self.assertEqual(
            meta["regenerated_from_message_id"], self.assistant_message["message_id"]
        )
        self.assertEqual(meta["source_user_message_id"], self.user_message["message_id"])
        self.assertEqual(meta["regeneration_instruction"], "请更详细")

    def test_answer_with_regenerate_returns_version_metadata(self) -> None:
        """answer 重新生成：原问题作答、版本号递增、响应回填版本字段。"""
        supervisor = self._build_supervisor()
        response = supervisor.answer(
            "重新生成原回答",
            session_id=self.session_id,
            user_id=self.user_id,
            regenerate_from_message_id=self.assistant_message["message_id"],
            regeneration_instruction="请更详细",
        )
        self.assertEqual(response["question"], "2025年1月山西有几次灾害？")
        self.assertEqual(response["version"], 2)
        self.assertEqual(
            response["version_group_id"], f"user-{self.user_message['message_id']}"
        )
        self.assertEqual(
            response["regenerated_from_message_id"], self.assistant_message["message_id"]
        )
        self.assertEqual(response["regeneration_instruction"], "请更详细")
        self.assertIsNotNone(response["assistant_message_id"])
        # 新助手消息元数据写入版本组字段。
        saved = self.store.get_message(
            self.session_id, response["assistant_message_id"]
        )
        self.assertEqual(saved["metadata"]["version"], 2)
        self.assertEqual(saved["metadata"]["regenerated_from_message_id"],
                         self.assistant_message["message_id"])
        self.assertEqual(
            saved["metadata"]["version_group_id"],
            f"user-{self.user_message['message_id']}",
        )
        # 重新生成不新增用户消息（版本组保持单一用户问题）。
        messages = self.store.list_messages(self.session_id)
        self.assertEqual(
            [m["role"] for m in messages], ["user", "assistant", "assistant"]
        )

    def test_answer_normal_creates_version_group(self) -> None:
        """普通问答：version=1 且版本组为 user-{用户消息}。"""
        supervisor = self._build_supervisor()
        response = supervisor.answer(
            "2025年7月山西有几次灾害？",
            session_id=self.session_id,
            user_id=self.user_id,
        )
        self.assertEqual(response["version"], 1)
        self.assertIsNotNone(response["user_message_id"])
        self.assertEqual(
            response["version_group_id"], f"user-{response['user_message_id']}"
        )
        saved = self.store.get_message(
            self.session_id, response["assistant_message_id"]
        )
        self.assertEqual(saved["metadata"]["version"], 1)
        self.assertEqual(
            saved["metadata"]["version_group_id"],
            f"user-{response['user_message_id']}",
        )
        self.assertIsNone(saved["metadata"]["regenerated_from_message_id"])

    def test_stream_answer_forwards_regenerate_and_done_carries_id(self) -> None:
        """stream_answer 透传重新生成参数，done 载荷携带 message_id 与版本信息。"""
        supervisor = self._build_supervisor()
        events = list(
            supervisor.stream_answer(
                "重新生成原回答",
                session_id=self.session_id,
                user_id=self.user_id,
                regenerate_from_message_id=self.assistant_message["message_id"],
                regeneration_instruction="更简洁",
            )
        )
        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertIsNotNone(done["message_id"])
        self.assertEqual(done["version"], 2)
        self.assertEqual(
            done["version_group_id"], f"user-{self.user_message['message_id']}"
        )
        self.assertEqual(
            done["regenerated_from_message_id"], self.assistant_message["message_id"]
        )
        self.assertEqual(done["regeneration_instruction"], "更简洁")

    def test_done_payload_carries_message_fields(self) -> None:
        """_compact_done_payload 输出 message_id/版本/重生成字段。"""
        response = {
            "assistant_message_id": 42,
            "user_message_id": 7,
            "version_group_id": "user-7",
            "version": 3,
            "regenerated_from_message_id": 41,
            "regeneration_instruction": "加表格",
            "source_user_message_id": 7,
        }
        payload = _compact_done_payload(response)
        self.assertEqual(payload["message_id"], 42)
        self.assertEqual(payload["version"], 3)
        self.assertEqual(payload["version_group_id"], "user-7")
        self.assertEqual(payload["regenerated_from_message_id"], 41)
        self.assertEqual(payload["source_user_message_id"], 7)

    def test_regenerate_invalid_target_falls_back_to_recent_question(self) -> None:
        """目标不存在时降级：用最近用户问题作答且不写版本组。"""
        supervisor = self._build_supervisor()
        response = supervisor.answer(
            "重新生成原回答",
            session_id=self.session_id,
            user_id=self.user_id,
            regenerate_from_message_id=99999,
            regeneration_instruction="请更详细",
        )
        self.assertEqual(response["question"], "2025年1月山西有几次灾害？")


if __name__ == "__main__":
    unittest.main()

