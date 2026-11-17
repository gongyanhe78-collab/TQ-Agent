"""Agent 客户端取消与 partial 状态测试。"""

from __future__ import annotations

import threading
import unittest
from unittest.mock import MagicMock

from app.agents.supervisor.budget import (
    AgentBudget,
    BudgetTermination,
    BudgetTracker,
    TerminationReason,
)
from app.agents.supervisor import SupervisorAgent
from app.core.config import Settings
from app.services.query.idempotency import QueryIdempotencyRegistry
from app.storage.redis.client import RedisClient
from tests.unit.storage.test_redis_client import _FakeRedis


class _IdempotentSupervisor(SupervisorAgent):
    """真实 Supervisor 流程桩：只替换检索/合成内部实现。"""

    def __init__(self, registry: QueryIdempotencyRegistry) -> None:
        super().__init__(
            Settings.from_env(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            chat=MagicMock(),
            idempotency_registry=registry,
        )
        self.impl_calls = 0

    def _resolve_session(self, session_id, user_id, question) -> str:
        """固定返回测试会话，不访问数据库。"""
        return "session-1"

    def _answer_impl(
        self,
        question,
        filters,
        top_k,
        on_event=None,
        on_delta=None,
        memory_packet=None,
        cancel_event=None,
    ):
        """返回最小可缓存响应。"""
        self.impl_calls += 1
        return {
            "question": question,
            "answer": f"第{self.impl_calls}次回答",
            "route": "agent_loop",
            "llm_used": True,
            "llm_status": "ok",
            "filters": {},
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
            "termination_reason": "completed",
            "slots": {},
            "agent_runs": [],
            "budget": {},
        }


class CancellationBudgetTest(unittest.TestCase):
    """取消事件必须在下一个预算检查点终止 Agent。"""

    def test_cancel_event_raises_cancelled_reason(self) -> None:
        """客户端断开后 check 抛出 cancelled_by_client。"""
        cancel_event = threading.Event()
        cancel_event.set()
        tracker = BudgetTracker(
            AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            cancel_event=cancel_event,
        )

        with self.assertRaises(BudgetTermination) as context:
            tracker.check()

        self.assertEqual(
            context.exception.termination_reason,
            TerminationReason.CANCELLED_BY_CLIENT.value,
        )


class IdempotentAnswerTest(unittest.TestCase):
    """相同用户和幂等键只执行一次 Supervisor 内部链路。"""

    def test_duplicate_request_returns_cached_response(self) -> None:
        """第二次请求必须命中响应快照且不再次调用 _answer_impl。"""
        registry = QueryIdempotencyRegistry(
            RedisClient("redis://fake", client=_FakeRedis()),
            ttl_seconds=60,
        )
        supervisor = _IdempotentSupervisor(registry)

        first = supervisor.answer(
            "测试问题",
            idempotency_key="idem-1",
            user_id="u-1",
        )
        second = supervisor.answer(
            "测试问题",
            idempotency_key="idem-1",
            user_id="u-1",
        )

        self.assertEqual(first["answer"], "第1次回答")
        self.assertEqual(second["answer"], "第1次回答")
        self.assertTrue(second["duplicate"])
        self.assertEqual(supervisor.impl_calls, 1)


if __name__ == "__main__":
    unittest.main()
