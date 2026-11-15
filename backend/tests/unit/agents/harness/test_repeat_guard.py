"""RepeatCallGuardMiddleware（子 Agent 循环收敛守卫）单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.messages import AIMessage, HumanMessage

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


if __name__ == "__main__":
    unittest.main()
