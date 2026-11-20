"""第二层：SSE 实时 agent 执行事件单元测试（回调收集 + stream_answer 事件序）。"""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import MagicMock

from app.agents.supervisor import AgentBudget, SupervisorAgent
from app.agents.supervisor.agent import (
    AgentEventCallbackHandler,
    _callback_agent_label,
    _parse_callback_inputs,
)
from app.agents.harness.progress_bridge import get_progress_sink
from app.agents.harness.stream_model_middleware import current_stream_emit
from app.core.config import Settings


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _budget() -> AgentBudget:
    """构造宽松预算。"""
    return AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20)


def _build_supervisor(deep_agent: MagicMock | None = None) -> SupervisorAgent:
    """构造一个全部依赖打桩的 SupervisorAgent。"""
    return SupervisorAgent(
        _settings(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        budget=_budget(),
        deep_agent=deep_agent or MagicMock(),
        chat=MagicMock(),
    )


class _EventSupervisor(SupervisorAgent):
    """覆盖 answer：先回调两条事件再返回最小响应，验证 stream_answer 事件顺序。"""

    def answer(self, question, filters=None, top_k=10, request_id="", on_event=None, on_delta=None, session_id=None, user_id="anonymous"):
        if on_event is not None:
            on_event({"event_id": "e1", "type": "plan", "tool": "write_todos", "status": "running"})
            on_event({"event_id": "e1", "type": "plan", "tool": "write_todos", "status": "completed"})
        return {
            "question": question,
            "answer": "你好世界。这是第一句。第二句。",
            "route": "hybrid",
            "llm_used": True,
            "llm_status": "ok",
        }


class _RaiseSupervisor(SupervisorAgent):
    """覆盖 answer：直接抛异常，验证 stream_answer 透传 worker 异常。"""

    def answer(self, question, filters=None, top_k=10, request_id="", on_event=None, on_delta=None, session_id=None, user_id="anonymous"):
        raise RuntimeError("worker boom")


class TestParseHelpers(unittest.TestCase):
    """回调输入解析与 agent 标签归一化。"""

    def test_parse_callback_inputs(self) -> None:
        """dict 与 Python 字面量字符串都应解析为 dict；非法输入返回空 dict。"""
        self.assertEqual(_parse_callback_inputs({"a": 1}), {"a": 1})
        self.assertEqual(_parse_callback_inputs("{'a': 1}"), {"a": 1})
        self.assertEqual(_parse_callback_inputs("not a dict"), {})
        self.assertEqual(_parse_callback_inputs(""), {})
        self.assertEqual(_parse_callback_inputs(None), {})

    def test_agent_label_normalization(self) -> None:
        """主 Agent 名归一化为 supervisor，子 Agent 名保留。"""
        self.assertEqual(_callback_agent_label("risk_supervisor_deep_agent"), "supervisor")
        self.assertEqual(_callback_agent_label(""), "supervisor")
        self.assertEqual(_callback_agent_label("pg_agent"), "pg_agent")
        self.assertEqual(_callback_agent_label("smart_case_match_agent"), "smart_case_match_agent")


class TestAgentEventCallbackHandler(unittest.TestCase):
    """实时事件回调：plan/delegate/tool 生成、event_id 去重与 emit 推送。"""

    def test_collects_and_dedups_plan_delegate_tool(self) -> None:
        """write_todos/task/子 Agent 工具按 event_id 去重，running 原地变 completed。"""
        emitted: list[dict] = []
        handler = AgentEventCallbackHandler(emit=emitted.append)
        handler.on_tool_start(
            {"name": "write_todos"}, "",
            run_id="r1", inputs="{'todos': [{'content': '统计次数'}]}",
            metadata={"lc_agent_name": "risk_supervisor_deep_agent"},
        )
        handler.on_tool_end(object(), run_id="r1")
        handler.on_tool_start(
            {"name": "task"}, "",
            run_id="r2", inputs="{'subagent_type': 'pg_agent', 'description': '统计2025年7月次数'}",
            metadata={"lc_agent_name": "risk_supervisor_deep_agent"},
        )
        handler.on_tool_start(
            {"name": "pg_find_cases"}, "",
            run_id="r3", inputs="{'year': 2025}",
            metadata={"lc_agent_name": "pg_agent"},
        )
        handler.on_tool_end(object(), run_id="r3")
        handler.on_tool_end(object(), run_id="r2")

        # 三个 run_id 各只保留一条（completed 覆盖 running）。
        self.assertEqual(len(handler.events), 3)
        by_id = {event["event_id"]: event for event in handler.events}
        self.assertEqual(by_id["r1"]["type"], "plan")
        self.assertEqual(by_id["r1"]["tool"], "write_todos")
        self.assertEqual(by_id["r1"]["status"], "completed")
        self.assertEqual(by_id["r2"]["type"], "delegate")
        self.assertEqual(by_id["r2"]["agent"], "pg_agent")
        self.assertEqual(by_id["r2"]["task"], "统计2025年7月次数")
        self.assertEqual(by_id["r3"]["type"], "tool")
        self.assertEqual(by_id["r3"]["tool"], "pg_find_cases")
        self.assertEqual(by_id["r3"]["agent"], "pg_agent")
        self.assertEqual(by_id["r3"]["status"], "completed")

        # 实时推送按发生顺序：running -> completed -> running -> running -> completed -> completed。
        self.assertEqual(len(emitted), 6)
        self.assertEqual(emitted[0]["status"], "running")
        self.assertEqual(emitted[1]["status"], "completed")
        self.assertEqual([e["event_id"] for e in emitted], ["r1", "r1", "r2", "r3", "r3", "r2"])


class TestLlmGeneratingEvents(unittest.TestCase):
    """B3：LLM 生成期间应发出 generating 事件，消除长生成静止感。"""

    def test_llm_start_end_emits_generating(self) -> None:
        """on_llm_start/on_llm_end 按 run_id 去重，running 原地变 completed。"""
        emitted: list[dict] = []
        handler = AgentEventCallbackHandler(emit=emitted.append)
        handler.on_llm_start(
            {"model": "qwen"}, ["prompt"],
            run_id="llm-1",
            metadata={"lc_agent_name": "risk_supervisor_deep_agent"},
        )
        handler.on_llm_end(object(), run_id="llm-1")
        handler.on_llm_start(
            {"model": "qwen"}, ["prompt"],
            run_id="llm-2",
            metadata={"lc_agent_name": "smart_case_match_agent"},
        )

        self.assertEqual(len(handler.events), 2)
        by_id = {event["event_id"]: event for event in handler.events}
        self.assertEqual(by_id["llm-1"]["type"], "generating")
        self.assertEqual(by_id["llm-1"]["tool"], "llm")
        self.assertEqual(by_id["llm-1"]["agent"], "supervisor")
        self.assertEqual(by_id["llm-1"]["status"], "completed")
        self.assertEqual(by_id["llm-2"]["agent"], "smart_case_match_agent")
        self.assertEqual(by_id["llm-2"]["status"], "running")
        # 实时推送顺序：running -> completed -> running。
        self.assertEqual([e["status"] for e in emitted], ["running", "completed", "running"])

    def test_llm_end_without_start_is_ignored(self) -> None:
        """未匹配 start 的 on_llm_end 应被忽略，不产生事件。"""
        handler = AgentEventCallbackHandler()
        handler.on_llm_end(object(), run_id="ghost")
        self.assertEqual(handler.events, [])

    def test_emit_llm_event_pushes_running_then_completed(self) -> None:
        """主 Agent 合成阶段手动补发的 generating 事件：running→completed 同 id。"""
        from app.agents.supervisor.agent import _emit_llm_event
        emitted: list[dict] = []
        _emit_llm_event(emitted.append, "loop-llm-synthesize", status="running")
        _emit_llm_event(emitted.append, "loop-llm-synthesize", status="completed")
        _emit_llm_event(None, "llm-2", status="running")
        self.assertEqual(len(emitted), 2)
        self.assertEqual(emitted[0]["event_id"], "loop-llm-synthesize")
        self.assertEqual(emitted[0]["type"], "generating")
        self.assertEqual(emitted[0]["tool"], "llm")
        self.assertEqual(emitted[0]["agent"], "supervisor")
        self.assertEqual(emitted[0]["status"], "running")
        self.assertEqual(emitted[1]["status"], "completed")


class TestStreamAnswerEvents(unittest.TestCase):
    """stream_answer：agent_event 先于 retrieval/delta/done，且透传 worker 异常。"""

    def test_agent_events_yielded_before_retrieval(self) -> None:
        """事件顺序：agent_event × 2 → retrieval → delta → done。"""
        supervisor = _EventSupervisor(
            _settings(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), deep_agent=MagicMock(), chat=MagicMock(),
        )
        events = list(supervisor.stream_answer("测试问题", request_id="req-1"))
        types = [event["type"] for event in events]
        self.assertEqual(types[0], "start")
        self.assertEqual(types[0] and events[0].get("request_id"), "req-1")
        self.assertEqual(types[1], "agent_event")
        self.assertEqual(types[2], "agent_event")
        self.assertEqual(events[1]["event"]["event_id"], "e1")
        self.assertEqual(events[1]["event"]["type"], "plan")
        self.assertEqual(events[2]["event"]["event_id"], "e1")
        self.assertEqual(events[2]["event"]["status"], "completed")
        self.assertIn("retrieval", types)
        self.assertIn("delta", types)
        self.assertEqual(types[-1], "done")

    def test_worker_exception_is_reraisd(self) -> None:
        """worker 抛异常时 stream_answer 应透传，而不是挂起。"""
        supervisor = _RaiseSupervisor(
            _settings(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), deep_agent=MagicMock(), chat=MagicMock(),
        )
        with self.assertRaises(RuntimeError):
            list(supervisor.stream_answer("测试问题"))


class _StreamDeltaSupervisor(SupervisorAgent):
    """覆盖 answer：先回调 agent_event 与回答增量，再返回固定响应。"""

    def answer(self, question, filters=None, top_k=10, request_id="", on_event=None, on_delta=None, session_id=None, user_id="anonymous"):
        if on_event is not None:
            on_event({"event_id": "e1", "type": "tool", "tool": "pg_find_cases", "status": "completed"})
        if on_delta is not None:
            on_delta("第一句。")
            on_delta("第二句。")
        return {
            "question": question,
            "answer": "第一句。第二句。",
            "route": "agent_loop",
            "llm_used": True,
            "llm_status": "ok",
        }


class TestStreamAnswerStreamingDeltas(unittest.TestCase):
    """真流式回答增量：agent_event 后立即推 delta，收尾不重复切句。"""

    def _build(self) -> SupervisorAgent:
        """构造 _StreamDeltaSupervisor。"""
        return _StreamDeltaSupervisor(
            _settings(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), deep_agent=MagicMock(), chat=MagicMock(),
        )

    def test_streamed_deltas_forwarded_and_not_resplit(self) -> None:
        """事件顺序：start → agent_event → delta × 2 → retrieval → done，且无重复切句。"""
        supervisor = self._build()
        events = list(supervisor.stream_answer("测试问题", request_id="req-2"))
        types = [event["type"] for event in events]
        self.assertEqual(types[0], "start")
        self.assertEqual(types[1], "agent_event")
        self.assertEqual(types[2], "delta")
        self.assertEqual(types[3], "delta")
        self.assertEqual(types[-2], "retrieval")
        self.assertEqual(types[-1], "done")
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        self.assertEqual(deltas, ["第一句。", "第二句。"])


class TestSynthesizeStreamingHelper(unittest.TestCase):
    """_synthesize_streaming：把增量逐段交给 on_delta，返回最终响应。"""

    def test_forwards_deltas_and_returns_response(self) -> None:
        """qa.synthesize_stream 的 delta 逐段回调，最后一条 response 返回。"""
        supervisor = _build_supervisor()
        supervisor.qa.synthesize_stream.return_value = iter([
            {"delta": "a"},
            {"delta": "b"},
            {"response": {"answer": "ab"}},
        ])
        received: list[str] = []
        response = supervisor._synthesize_streaming(MagicMock(), received.append)
        self.assertEqual(received, ["a", "b"])
        self.assertEqual(response["answer"], "ab")


class TestInvokeDeepGraphEvents(unittest.TestCase):
    """_invoke_deep_graph：提供 on_event 时挂事件回调并返回 agent_events。"""

    def test_attaches_event_handler_and_returns_events(self) -> None:
        """config 携带 AgentEventCallbackHandler，结果含 agent_events 键。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": []}
        supervisor = _build_supervisor(deep_agent=deep_agent)
        emitted: list[dict] = []
        result = supervisor._invoke_deep_graph("任务", on_event=emitted.append)
        self.assertIn("agent_events", result)
        self.assertEqual(result["agent_events"], [])
        callbacks = deep_agent.invoke.call_args.kwargs["config"]["callbacks"]
        self.assertTrue(
            any(isinstance(cb, AgentEventCallbackHandler) for cb in callbacks)
        )

    def test_without_on_event_returns_plain_result(self) -> None:
        """非流式：不挂事件回调，结果不含 agent_events 键。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": []}
        supervisor = _build_supervisor(deep_agent=deep_agent)
        result = supervisor._invoke_deep_graph("任务")
        self.assertNotIn("agent_events", result)
        callbacks = deep_agent.invoke.call_args.kwargs.get("config", {}).get("callbacks") or []
        self.assertFalse(
            any(isinstance(cb, AgentEventCallbackHandler) for cb in callbacks)
        )

    def test_on_delta_is_visible_inside_graph_invoke(self) -> None:
        """deep_agent.invoke 执行期间必须能看到本轮 emit，且结束后自动复位。"""
        deep_agent = MagicMock()
        emitted: list[str] = []
        seen: list[object] = []

        def invoke(*args, **kwargs):
            """记录图调用期间 ContextVar 中的回调。"""
            seen.append(current_stream_emit())
            return {"messages": []}

        deep_agent.invoke.side_effect = invoke
        supervisor = _build_supervisor(deep_agent=deep_agent)

        supervisor._invoke_deep_graph("任务", on_delta=emitted.append)

        self.assertEqual(len(seen), 1)
        self.assertIsNotNone(seen[0])
        seen[0]("流式")
        self.assertEqual(emitted, ["流式"])
        self.assertIsNone(current_stream_emit())


if __name__ == "__main__":
    unittest.main()

class TestDeepGraphProgressBridge(unittest.TestCase):
    """_invoke_deep_graph 应把图内进度快照翻译成 progress 事件并复位上下文。"""

    def test_bridges_smart_case_progress_to_sse(self) -> None:
        """图执行期间 sink 可用，快照被翻译为 progress 事件推送；结束后复位。"""
        emitted: list[dict] = []
        deep_agent = MagicMock()

        def fake_invoke(*args: Any, **kwargs: Any) -> dict:
            # 图内部（同一线程）应能读到进度回调并推送快照。
            sink = get_progress_sink()
            self.assertIsNotNone(sink)
            sink({
                "node": "extract_case_references",
                "message": "正在提炼第 2/3 个相似个例",
                "percentage": 77,
            })
            return {"messages": []}

        deep_agent.invoke.side_effect = fake_invoke
        supervisor = _build_supervisor(deep_agent=deep_agent)
        supervisor._invoke_deep_graph("委派任务", on_event=emitted.append, on_delta=None)

        progress_events = [item for item in emitted if item.get("type") == "progress"]
        self.assertEqual(len(progress_events), 1)
        event = progress_events[0]
        self.assertEqual(event["message"], "正在提炼第 2/3 个相似个例")
        self.assertEqual(event["agent"], "smart_case_match_agent")
        self.assertEqual(event["node"], "extract_case_references")
        self.assertEqual(event["percentage"], 77)
        self.assertEqual(event["status"], "running")
        # 图调用结束（含异常路径）后 sink 必须复位，避免跨请求泄漏。
        self.assertIsNone(get_progress_sink())

    def test_resets_sink_on_exception(self) -> None:
        """图调用抛异常时 sink 也要复位。"""
        deep_agent = MagicMock()
        deep_agent.invoke.side_effect = RuntimeError("graph boom")
        supervisor = _build_supervisor(deep_agent=deep_agent)
        with self.assertRaises(RuntimeError):
            supervisor._invoke_deep_graph("委派任务", on_event=lambda _r: None)
        self.assertIsNone(get_progress_sink())

