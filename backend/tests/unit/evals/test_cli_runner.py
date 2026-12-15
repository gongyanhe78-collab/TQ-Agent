"""真实评测执行器多轮行为测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.cli import _real_runner_factory
from evals.schemas.dataset import GoldenCase


class _Supervisor:
    """记录多轮评测调用；chunks 可由测试注入以验证上下文快照。"""

    def __init__(self) -> None:
        self.calls = []
        self.chunks: list[dict] = []

    def answer(self, question, **kwargs):
        self.calls.append({"question": question, **kwargs})
        return {
            "question": question,
            "answer": "回答",
            "route": "agent_loop",
            "session_id": "session-1",
            "cases": [{"case_code": "2025-07-03"}],
            "chunks": self.chunks,
            "citations": [],
        }


class _Container:
    """提供评测执行器所需 Supervisor。"""

    def __init__(self) -> None:
        self.supervisor = _Supervisor()


class RealRunnerTest(unittest.TestCase):
    """多轮样例必须先执行 setup，再复用同一会话执行目标问题。"""

    def test_conversation_setup_reuses_session(self) -> None:
        """setup 与目标问题应使用同一 eval 用户和 session_id。"""
        container = _Container()
        runner = _real_runner_factory(container, "eval-user")
        case = GoldenCase(
            case_id="mt-1",
            category="多轮",
            question="它影响哪些地区",
            conversation_setup=["先分析7月暴雨"],
            expected_route="agent_loop",
            expected_case_codes=["2025-07-03"],
        )

        result = runner(case)

        self.assertEqual(result.actual_route, "agent_loop")
        self.assertEqual([call["question"] for call in container.supervisor.calls], [
            "先分析7月暴雨",
            "它影响哪些地区",
        ])
        self.assertIsNone(container.supervisor.calls[0]["session_id"])
        self.assertEqual(container.supervisor.calls[1]["session_id"], "session-1")
        self.assertEqual(container.supervisor.calls[1]["user_id"], "eval-user")


if __name__ == "__main__":
    unittest.main()

class RealRunnerContextTest(unittest.TestCase):
    """真实执行器应把检索 chunks 的 title+text 快照为 Ragas 上下文。"""

    def test_runner_snapshots_contexts(self) -> None:
        """chunks 文本应进入 result.contexts，供 Ragas 客观指标评估。"""
        container = _Container()
        container.supervisor.chunks = [
            {"chunk_id": "chunk-1", "title": "标题", "text": "正文"},
        ]
        runner = _real_runner_factory(container, "eval-user")
        case = GoldenCase(
            case_id="c1",
            category="检索",
            question="q",
            expected_route="agent_loop",
        )
        result = runner(case)
        self.assertEqual(result.contexts, ["标题\n正文"])
