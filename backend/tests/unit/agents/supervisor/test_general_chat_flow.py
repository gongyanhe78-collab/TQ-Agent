"""开放域问答接入 general_web_agent 的 Supervisor 流程测试。"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from app.agents.harness.stream_model_middleware import current_stream_emit
from app.agents.supervisor import AgentBudget, BudgetTracker, SupervisorAgent
from app.agents.supervisor.agent import AgentEventCallbackHandler
from app.core.config import Settings
from app.services.query.relevance import RelevanceDecision


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


class _FakeQa:
    """最小问答桩。"""


class GeneralChatFlowTest(unittest.TestCase):
    """Supervisor 应把无关问题交给可规划的开放域 Agent。"""

    def test_general_agent_events_and_deltas_are_forwarded(self) -> None:
        """write_todos 事件与最终正文必须实时转给 SSE 回调。"""
        general_agent = MagicMock()
        emitted_events: list[dict] = []
        emitted_deltas: list[str] = []

        def invoke(_payload, config=None):
            """模拟图执行期工具回调和最终流式回答。"""
            handler = next(
                callback
                for callback in config["callbacks"]
                if isinstance(callback, AgentEventCallbackHandler)
            )
            handler.on_tool_start(
                {"name": "write_todos"},
                "",
                run_id="todo-1",
                inputs='{"todos": [{"content": "查询南昌天气"}]}',
                metadata={"lc_agent_name": "general_web_agent"},
            )
            handler.on_tool_end(object(), run_id="todo-1")
            current_stream_emit()("南昌18℃有小雨，重庆21℃多云。")
            return {
                "messages": [AIMessage(content="南昌18℃有小雨，重庆21℃多云。")],
            }

        general_agent.invoke.side_effect = invoke
        supervisor = SupervisorAgent(
            _settings(),
            MagicMock(),
            _FakeQa(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            budget=AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20),
            chat=MagicMock(),
            general_agent=general_agent,
        )
        decision = RelevanceDecision(
            verdict="unrelated",
            confidence=0.9,
            reason="非山西地点实时天气",
            source="rule",
        )

        response = supervisor._answer_general(
            "今天南昌天气和重庆相比怎么样",
            decision,
            BudgetTracker(supervisor.budget),
            on_event=emitted_events.append,
            on_delta=emitted_deltas.append,
        )

        self.assertEqual(response["route"], "general_chat")
        self.assertTrue(response["web_search"])
        self.assertEqual(emitted_deltas, ["南昌18℃有小雨，重庆21℃多云。"])
        self.assertTrue(any(event.get("tool") == "write_todos" for event in emitted_events))
        self.assertTrue(any(run.get("tool") == "write_todos" for run in response["agent_runs"]))

    def test_general_agent_failure_falls_back_to_one_shot_search(self) -> None:
        """开放域图异常时应回退旧版单次联网回答，服务不失败。"""
        general_agent = MagicMock()
        general_agent.invoke.side_effect = RuntimeError("graph down")
        chat = MagicMock()
        chat.is_available.return_value = True
        chat.answer_general.return_value = "旧版联网回答。"
        supervisor = SupervisorAgent(
            _settings(),
            MagicMock(),
            _FakeQa(),
            MagicMock(),
            MagicMock(),
            MagicMock(),
            budget=AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20),
            chat=chat,
            general_agent=general_agent,
        )
        decision = RelevanceDecision(
            verdict="unrelated",
            confidence=0.9,
            reason="开放域问题",
            source="rule",
        )

        response = supervisor._answer_general(
            "台风是怎么形成的",
            decision,
            BudgetTracker(supervisor.budget),
        )

        self.assertEqual(response["answer"], "旧版联网回答。")
        self.assertEqual(response["llm_status"], "called_with_web_search")
        chat.answer_general.assert_called_once_with("台风是怎么形成的")


if __name__ == "__main__":
    unittest.main()
