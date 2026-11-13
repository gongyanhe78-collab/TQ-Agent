"""PG 子 Agent 计数模式单元测试：COUNT/GROUP BY + 个例事实装载。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.pg_agent.agent import PGAgent
from app.agents.protocol import ResultMessage, SubAgentStatus, TaskMessage
from app.core.config import Settings


class TestPGAgentCountMode(unittest.TestCase):
    """count 任务应走确定性计数工具并返回 counts 与 cases。"""

    def _task(self) -> TaskMessage:
        """构造计数任务消息。"""
        return TaskMessage(
            task_id="t-count",
            agent_id="pg_agent",
            instruction="2025年7月山西发生了多少次灾害",
            context={
                "question": "2025年7月山西发生了多少次灾害",
                "count": True,
                "group_by": ["month"],
                "slots": {"count_question": True, "group_by": ["month"]},
            },
            budget={"model_calls": 2},
        )

    def test_count_mode_returns_counts_and_cases(self) -> None:
        """命中时返回 total/groups/case_ids 与装载的个例事实。"""
        pg_counter = MagicMock(
            return_value={
                "total": 6,
                "groups": [{"key": "7", "count": 6, "dimension": "month"}],
                "case_ids": ["c1", "c2"],
            }
        )
        loaded = [{"case_id": "c1", "title": "7月过程1"}]
        agent = PGAgent(Settings.from_env(), pg_counter=pg_counter)
        with patch("app.agents.pg_agent.agent._default_load_cases",
                   return_value=loaded):
            result = agent.run(self._task())

        self.assertEqual(result.status, SubAgentStatus.COMPLETED)
        self.assertEqual(result.evidence["counts"]["total"], 6)
        self.assertEqual(result.evidence["counts"]["case_ids"], ["c1", "c2"])
        self.assertEqual(result.evidence["cases"], loaded)
        self.assertEqual(result.suggested_next, "milvus_agent")
        self.assertEqual(result.stats["model_calls"], 0)

    def test_count_mode_zero_total_insufficient(self) -> None:
        """计数为 0 时判定不充分且不装载个例。"""
        pg_counter = MagicMock(
            return_value={"total": 0, "groups": [], "case_ids": []}
        )
        agent = PGAgent(Settings.from_env(), pg_counter=pg_counter)
        with patch("app.agents.pg_agent.agent._default_load_cases") as loader:
            result = agent.run(self._task())

        self.assertEqual(result.status, SubAgentStatus.INSUFFICIENT)
        self.assertEqual(result.evidence["counts"]["total"], 0)
        self.assertEqual(result.evidence["cases"], [])
        loader.assert_not_called()

    def test_count_mode_failure_returns_failed(self) -> None:
        """计数工具异常时返回 FAILED 且带可读反思。"""
        agent = PGAgent(
            Settings.from_env(),
            pg_counter=MagicMock(side_effect=RuntimeError("连接失败")),
        )
        result = agent.run(self._task())

        self.assertEqual(result.status, SubAgentStatus.FAILED)
        self.assertIn("计数失败", result.reflection)


if __name__ == "__main__":
    unittest.main()
