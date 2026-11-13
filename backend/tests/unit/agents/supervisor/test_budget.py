"""Supervisor 预算单元测试：预算超限终止。"""

from __future__ import annotations

import unittest

from app.agents.supervisor.budget import (
    AgentBudget,
    BudgetTermination,
    BudgetTracker,
    TerminationReason,
)


class TestBudgetTracker(unittest.TestCase):
    """预算计数器行为。"""

    def test_model_call_budget_exceeded(self) -> None:
        """模型调用超过上限时抛出 BudgetTermination。"""
        budget = AgentBudget(max_seconds=60, max_steps=4, max_model_calls=1)
        tracker = BudgetTracker(budget)
        tracker.check()
        tracker.count_model_call()
        with self.assertRaises(BudgetTermination) as ctx:
            tracker.check()
        self.assertEqual(
            ctx.exception.termination_reason,
            TerminationReason.MODEL_CALL_BUDGET_EXCEEDED.value,
        )

    def test_step_budget_exceeded(self) -> None:
        """循环轮数超过上限时抛出 BudgetTermination。"""
        budget = AgentBudget(max_seconds=60, max_steps=2)
        tracker = BudgetTracker(budget)
        tracker.steps = 2
        with self.assertRaises(BudgetTermination) as ctx:
            tracker.check()
        self.assertEqual(
            ctx.exception.termination_reason,
            TerminationReason.STEP_BUDGET_EXCEEDED.value,
        )

    def test_stats_serializable(self) -> None:
        """统计字典可 JSON 序列化。"""
        budget = AgentBudget()
        tracker = BudgetTracker(budget)
        tracker.count_tool_call()
        data = tracker.to_dict()
        self.assertIn("steps", data)
        self.assertIn("model_calls", data)
        self.assertEqual(data["tool_calls"], 1)


if __name__ == "__main__":
    unittest.main()
