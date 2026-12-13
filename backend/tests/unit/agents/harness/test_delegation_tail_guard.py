"""DelegationTailGuardMiddleware（委派收尾收敛守卫）单元测试。

覆盖：write_todos 全任务一次、子 Agent 返回后禁止无关检索、
纯文本回答/委派本身/委派前检索不误伤、白名单放行、无状态按会话隔离。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.harness.delegation_tail_guard import DelegationTailGuardMiddleware


def _ai(name: str, args: dict, call_id: str) -> AIMessage:
    """构造带单个工具调用的 AIMessage。"""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


def _delegate_returned_messages() -> list:
    """构造"子 Agent 已返回结果"的消息序列（task 调用 + 对应 ToolMessage）。"""
    return [
        HumanMessage(content="请分析当前暴雨过程并找相似个例参考"),
        _ai("task", {"subagent_type": "smart_case_match_agent", "description": "匹配相似个例"}, "task1"),
        ToolMessage(content='{"matched_cases": []}', tool_call_id="task1"),
    ]


class TestDelegationTailGuard(unittest.TestCase):
    """委派收尾收敛：write_todos 一次 + 子 Agent 返回后禁止无关检索。"""

    def test_first_write_todos_allowed(self) -> None:
        """第一次 write_todos（建立计划）应放行。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": [HumanMessage(content="分析")]}
        state["messages"].append(_ai("write_todos", {"todos": [{"content": "检索"}]}, "w1"))
        self.assertIsNone(guard.after_model(state, None))

    def test_second_write_todos_blocked(self) -> None:
        """第二次 write_todos（冗余规划）应被拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": [HumanMessage(content="分析")]}
        state["messages"].append(_ai("write_todos", {"todos": [{"content": "第一步"}]}, "w1"))
        guard.after_model(state, None)
        state["messages"].append(_ai("write_todos", {"todos": [{"content": "收尾"}]}, "w2"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("禁止再次规划", result["messages"][0].content)

    def test_retrieval_blocked_after_delegate_returned(self) -> None:
        """子 Agent 已返回后调用 pg_find_cases 应被拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": _delegate_returned_messages()}
        state["messages"].append(_ai("pg_find_cases", {"case_ids": ["c1"]}, "p1"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("无关检索", result["messages"][0].content)

    def test_milvus_blocked_after_delegate_returned(self) -> None:
        """子 Agent 已返回后调用 milvus_search_chunks 应被拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": _delegate_returned_messages()}
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "m1"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("无关检索", result["messages"][0].content)

    def test_final_answer_text_not_blocked(self) -> None:
        """子 Agent 返回后模型直接输出最终回答（无工具调用）不应拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": _delegate_returned_messages()}
        state["messages"].append(AIMessage(content="最终结论：相似个例为…"))
        self.assertIsNone(guard.after_model(state, None))

    def test_retrieval_before_delegate_allowed(self) -> None:
        """委派之前正常检索/规划不应拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": [HumanMessage(content="统计7月灾害")]}
        state["messages"].append(_ai("pg_find_cases", {"start_date": "2025-07"}, "p1"))
        self.assertIsNone(guard.after_model(state, None))

    def test_task_delegate_after_returned_allowed(self) -> None:
        """子 Agent 返回后再次 task 委派（多目标场景）不应拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": _delegate_returned_messages()}
        state["messages"].append(
            _ai("task", {"subagent_type": "pg_agent", "description": "再查1月"}, "task2")
        )
        self.assertIsNone(guard.after_model(state, None))

    def test_allowed_retrievals_whitelist(self) -> None:
        """白名单内的检索类工具在委派返回后仍可调用。"""
        guard = DelegationTailGuardMiddleware(
            allowed_retrievals_after_delegate=frozenset({"pg_find_cases"})
        )
        state: dict = {"messages": _delegate_returned_messages()}
        state["messages"].append(_ai("pg_find_cases", {"case_ids": ["c1"]}, "p1"))
        self.assertIsNone(guard.after_model(state, None))
        # 白名单外的 milvus_search_chunks 仍被拦截。
        state["messages"].append(_ai("milvus_search_chunks", {"question": "暴雨"}, "m1"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)

    def test_state_isolated_per_invoke(self) -> None:
        """同一守卫实例跨会话不因历史状态误伤（无状态化）。"""
        guard = DelegationTailGuardMiddleware()
        # 会话 A：子 Agent 已返回后又查库，应被拦截。
        state_a: dict = {"messages": _delegate_returned_messages()}
        state_a["messages"].append(_ai("pg_find_cases", {"case_ids": ["c1"]}, "p1"))
        self.assertIsNotNone(guard.after_model(state_a, None))
        # 会话 B：全新消息，第一次 write_todos 不应被会话 A 误伤。
        state_b: dict = {"messages": [HumanMessage(content="会话B")]}
        state_b["messages"].append(_ai("write_todos", {"todos": [{"content": "第一步"}]}, "w1"))
        self.assertIsNone(guard.after_model(state_b, None))

    def test_write_todos_blocked_even_before_delegate(self) -> None:
        """write_todos 规则独立于委派：未委派时第二次 write_todos 也应拦截。"""
        guard = DelegationTailGuardMiddleware()
        state: dict = {"messages": [HumanMessage(content="统计")]}
        state["messages"].append(_ai("write_todos", {"todos": [{"content": "a"}]}, "w1"))
        guard.after_model(state, None)
        state["messages"].append(_ai("write_todos", {"todos": [{"content": "b"}]}, "w2"))
        result = guard.after_model(state, None)
        self.assertIsNotNone(result)
        self.assertIn("禁止再次规划", result["messages"][0].content)


if __name__ == "__main__":
    unittest.main()
