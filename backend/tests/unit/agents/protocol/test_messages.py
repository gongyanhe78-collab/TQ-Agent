"""A2A 协议单元测试：任务/结果消息与 AgentCard 序列化。"""

from __future__ import annotations

import unittest

from app.agents.protocol import AgentCard, ResultMessage, SubAgentStatus, TaskMessage


class TestTaskMessage(unittest.TestCase):
    """任务消息构造与序列化。"""

    def test_to_dict_round_trip(self) -> None:
        """消息字典往返转换保持关键字段。"""
        task = TaskMessage(
            task_id="t-001",
            agent_id="pg_agent",
            instruction="查询高温个例",
            context={"question": "2025年7月高温多少度"},
            budget={"model_calls": 2},
        )
        data = task.to_dict()
        self.assertEqual(data["task_id"], "t-001")
        self.assertEqual(data["agent_id"], "pg_agent")
        self.assertEqual(data["context"]["question"], "2025年7月高温多少度")


class TestResultMessage(unittest.TestCase):
    """结果消息状态与审计记录。"""

    def test_insufficient_with_suggested_next(self) -> None:
        """证据不足时携带 suggested_next 供主 Agent 升级。"""
        result = ResultMessage(
            task_id="t-001",
            agent_id="pg_agent",
            status=SubAgentStatus.INSUFFICIENT,
            reflection="缺 location",
            suggested_next="milvus_agent",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 12},
        )
        self.assertEqual(str(result.status), "insufficient")
        self.assertEqual(result.suggested_next, "milvus_agent")
        run = result.record_run("step1", 12)
        self.assertEqual(run["run_id"], "step1")
        self.assertEqual(run["agent_id"], "pg_agent")
        self.assertEqual(run["status"], "insufficient")

    def test_record_run_carries_agent_type(self) -> None:
        """record_run 审计记录应带 type=agent，供前端执行流面板渲染子 Agent 行。"""
        result = ResultMessage(
            task_id="t-002",
            agent_id="milvus_agent",
            status=SubAgentStatus.COMPLETED,
            reflection="已检索到站点级原文",
            stats={"model_calls": 1, "tool_calls": 2, "elapsed_ms": 34},
        )
        run = result.record_run("step2", 34)
        self.assertEqual(run["type"], "agent")
        self.assertEqual(run["agent_id"], "milvus_agent")
        self.assertEqual(run["reflection"], "已检索到站点级原文")
        self.assertEqual(run["elapsed_ms"], 34)


class TestAgentCard(unittest.TestCase):
    """AgentCard 能力描述与序列化。"""

    def test_to_dict(self) -> None:
        """卡片字典包含调度所需全部字段。"""
        card = AgentCard(
            agent_id="pg_agent",
            display_name="PG 子 Agent",
            description="结构化检索",
            tools=("pg_find_cases",),
            budget_hint=2,
        )
        data = card.to_dict()
        self.assertEqual(data["agent_id"], "pg_agent")
        self.assertEqual(data["budget_hint"], 2)
        self.assertIn("pg_find_cases", data["tools"])


if __name__ == "__main__":
    unittest.main()
