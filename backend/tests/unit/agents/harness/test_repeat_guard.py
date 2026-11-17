"""RepeatCallGuardMiddleware（Agent 循环收敛守卫）单元测试。

覆盖：相同参数重复拦截、参数变化放行、超轮数强制收尾、
无状态按会话隔离、stop_when_useful 内容感知豁免。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.harness.repeat_guard import RepeatCallGuardMiddleware


def _ai(name: str, args: dict, call_id: str) -> AIMessage:
    """构造带单个工具调用的 AIMessage。"""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


class TestRepeatCallGuard(unittest.TestCase):
    """相同参数重复调用应被拦截，参数变化不应误伤，超轮数应强制收尾。"""

    def test_duplicate_call_returns_error(self) -> None:
        """相邻两次工具调用参数完全相同（未根据失败调整）达阈值应返回错误提示。"""
        guard = RepeatCallGuardMiddleware(max_rounds=10, duplicate_threshold=2)
        state: dict = {"messages": [HumanMessage(content="检索")]}
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "t1"))
        self.assertIsNone(guard.after_model(state, None))

        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "t2"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("重复", result["messages"][0].content)

    def test_changed_args_reset_counter(self) -> None:
        """参数有变化说明根据上次失败调整，计数清零、不误伤。"""
        guard = RepeatCallGuardMiddleware(max_rounds=10, duplicate_threshold=2)
        state: dict = {"messages": [HumanMessage(content="检索")]}
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "t1"))
        guard.after_model(state, None)

        state["messages"].append(_ai("milvus_search_chunks", {"question": "高温"}, "t2"))
        self.assertIsNone(guard.after_model(state, None))

        state["messages"].append(_ai("milvus_search_chunks", {"question": "高温"}, "t3"))
        self.assertIsNotNone(guard.after_model(state, None))

    def test_max_rounds_forces_conclusion(self) -> None:
        """累计工具调用超上限应强制收尾（即使每次参数都不同）。"""
        guard = RepeatCallGuardMiddleware(max_rounds=2, duplicate_threshold=10)
        state: dict = {"messages": [HumanMessage(content="检索")]}
        result = None
        for index in range(3):
            state["messages"].append(
                _ai("milvus_search_chunks", {"question": f"q{index}"}, f"t{index}")
            )
            result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("上限", result["messages"][0].content)

    def test_no_tool_call_returns_none(self) -> None:
        """模型未调用工具（准备给结论）时不应拦截。"""
        guard = RepeatCallGuardMiddleware(max_rounds=4, duplicate_threshold=2)
        state: dict = {"messages": [HumanMessage(content="检索"), AIMessage(content="结论")]}
        self.assertIsNone(guard.after_model(state, None))

    def test_state_isolated_per_invoke(self) -> None:
        """同一守卫实例跨会话（不同 messages）不因历史状态误伤（无状态化）。"""
        guard = RepeatCallGuardMiddleware(max_rounds=2, duplicate_threshold=10)
        # 会话 A：连续 3 次调用（超上限），守卫应在会话 A 末尾强制收尾。
        state_a: dict = {"messages": [HumanMessage(content="会话A")]}
        for index in range(3):
            state_a["messages"].append(
                _ai("pg_find_cases", {"case_ids": [f"c{index}"]}, f"a{index}")
            )
            guard.after_model(state_a, None)
        # 会话 B：全新 messages，第一次调用不应被会话 A 的累计计数误伤。
        state_b: dict = {
            "messages": [
                HumanMessage(content="会话B"),
                _ai("pg_find_cases", {"case_ids": ["c1"]}, "b1"),
            ]
        }
        self.assertIsNone(guard.after_model(state_b, None))

    def test_stop_when_useful_waives_max_rounds(self) -> None:
        """stop_when_useful=True 且最近一次工具调用返回非空结果时不强制收尾。"""
        guard = RepeatCallGuardMiddleware(
            max_rounds=2, duplicate_threshold=10, stop_when_useful=True
        )
        state: dict = {"messages": [HumanMessage(content="检索")]}
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "t1"))
        state["messages"].append(ToolMessage(content="chunks: [片段1]", tool_call_id="t1"))
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨2"}, "t2"))
        state["messages"].append(ToolMessage(content="chunks: [片段2]", tool_call_id="t2"))
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨3"}, "t3"))
        # 累计 3 次 > max_rounds=2，但最近一次工具调用（t2）返回非空 → 豁免。
        self.assertIsNone(guard.after_model(state, None))

    def test_stop_when_useful_error_result_still_forces(self) -> None:
        """stop_when_useful=True 但最近一次工具调用返回错误/空时不豁免上限。"""
        guard = RepeatCallGuardMiddleware(
            max_rounds=2, duplicate_threshold=10, stop_when_useful=True
        )
        state: dict = {"messages": [HumanMessage(content="检索")]}
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "t1"))
        state["messages"].append(
            ToolMessage(content="Error: 检索超时", tool_call_id="t1", status="error")
        )
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨2"}, "t2"))
        state["messages"].append(
            ToolMessage(content="Error: 检索超时", tool_call_id="t2", status="error")
        )
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨3"}, "t3"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("上限", result["messages"][0].content)


if __name__ == "__main__":
    unittest.main()
