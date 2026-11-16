# -*- coding: utf-8 -*-
"""P4 Supervisor 集成单元测试：长期记忆画像注入 + 候选提取落库（假服务）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.agents.supervisor import AgentBudget, SupervisorAgent
from app.core.config import Settings


class _FakeMemoryService:
    """记录调用并返回固定画像/候选的假长期记忆服务。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.profile_text = "以后重点关注暴雨；关注晋北地区"
        self.candidates = [
            {
                "content": "以后重点关注暴雨",
                "memory_type": "preference",
                "confidence": 0.85,
                "session_id": "s-1",
            }
        ]

    def context_text_for_user(self, user_id: str) -> str:
        self.calls.append(("context_text_for_user", user_id))
        return self.profile_text

    def extract_candidates(self, *, user_id, session_id, messages, source_message_id=None):
        self.calls.append(("extract_candidates", user_id, session_id, messages))
        return self.candidates

    def ingest_candidates(self, user_id, candidates):
        self.calls.append(("ingest_candidates", user_id, candidates))
        return candidates


def _supervisor(memory_factory=None) -> SupervisorAgent:
    """构造带假依赖的 Supervisor（不发起任何网络调用）。"""
    return SupervisorAgent(
        Settings.from_env(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
        memory_service=memory_factory,
    )


class TestMemoryIntegration(unittest.TestCase):
    """answer() 与长期记忆的交互。"""

    def test_answer_injects_profile_and_ingests_candidates(self) -> None:
        """回答前读取画像并注入记忆包；回答后从用户消息提取候选落库。"""
        fake = _FakeMemoryService()
        supervisor = _supervisor(memory_factory=lambda uid: fake)
        response = {"answer": "回答", "route": "fast", "cases": []}
        with patch.object(supervisor, "_answer_impl", return_value=response) as impl:
            result = supervisor.answer(
                "以后重点关注暴雨",
                session_id="s-1",
                user_id="u-1",
            )
        # 画像读取
        self.assertIn(("context_text_for_user", "u-1"), fake.calls)
        # 记忆包带画像文本
        kwargs = impl.call_args.kwargs
        self.assertEqual(kwargs["memory_packet"]["profile_text"], fake.profile_text)
        # 候选提取与落库
        extract_calls = [c for c in fake.calls if c[0] == "extract_candidates"]
        self.assertEqual(len(extract_calls), 1)
        self.assertEqual(extract_calls[0][1], "u-1")
        self.assertEqual(extract_calls[0][2], "s-1")
        self.assertEqual(extract_calls[0][3][0]["content"], "以后重点关注暴雨")
        self.assertIn(("ingest_candidates", "u-1", fake.candidates), fake.calls)
        self.assertEqual(result["session_id"], "s-1")

    def test_answer_tolerates_memory_failure(self) -> None:
        """长期记忆服务抛异常时回答不被阻塞。"""
        def boom(*_args, **_kwargs):
            raise RuntimeError("memory down")

        fake = MagicMock()
        fake.context_text_for_user.side_effect = boom
        fake.extract_candidates.side_effect = boom
        supervisor = _supervisor(memory_factory=lambda uid: fake)
        with patch.object(supervisor, "_answer_impl", return_value={"answer": "回答"}) as impl:
            result = supervisor.answer("2025年7月山西暴雨", session_id="s-2", user_id="u-1")
        self.assertEqual(result["answer"], "回答")
        self.assertEqual(result["session_id"], "s-2")


if __name__ == "__main__":
    unittest.main()
