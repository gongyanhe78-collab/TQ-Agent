"""Object 子 Agent 单元测试：纯规则工具执行器。"""

from __future__ import annotations

import unittest

from app.agents.object_agent import ObjectAgent
from app.agents.protocol import SubAgentStatus, TaskMessage
from app.core.config import Settings


def _fake_lookup(settings, params):
    """模拟图件查询：返回固定图片列表。"""
    return {
        "images": [
            {
                "image_id": "img-1",
                "case_id": params.case_ids[0],
                "image_type": "实况图",
                "caption": "高温实况",
                "url": "http://localhost:9000/case-images/img-1",
            }
        ]
    }


class TestObjectAgent(unittest.TestCase):
    """ObjectAgent 任务执行。"""

    def test_run_completed(self) -> None:
        """有 case_ids 时返回完成结果。"""
        agent = ObjectAgent(Settings.from_env(), image_lookup=_fake_lookup)
        task = TaskMessage(
            task_id="t-1",
            agent_id="object_agent",
            instruction="装配图件",
            context={"case_ids": ["c1"], "disasters": ["高温"]},
        )
        result = agent.run(task)
        self.assertEqual(result.status, SubAgentStatus.COMPLETED)
        self.assertEqual(len(result.evidence["images"]), 1)
        self.assertEqual(result.evidence["images"][0]["url"], "http://localhost:9000/case-images/img-1")

    def test_run_missing_case_ids_failed(self) -> None:
        """缺少 case_ids 时返回失败。"""
        agent = ObjectAgent(Settings.from_env())
        task = TaskMessage(
            task_id="t-2",
            agent_id="object_agent",
            instruction="装配图件",
            context={},
        )
        result = agent.run(task)
        self.assertEqual(result.status, SubAgentStatus.FAILED)
        self.assertIn("缺少 case_ids", result.reflection)


if __name__ == "__main__":
    unittest.main()
