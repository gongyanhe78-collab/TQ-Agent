"""A/B 版 Deep Agent 路由测试（阶段7 修复：A/B 运行时接入，方案2 双实例路由）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.harness.deep_agents_runtime import AbDeepAgentRouter


class _FakeRegistry:
    """返回预置 A/B 模板的假 PromptRegistry。"""

    def __init__(self, template=None):
        """保存模板。"""
        self.template = template
        self.calls = []

    def get_prompt_ab(self, name, request_id):
        """记录调用并返回模板。"""
        self.calls.append((name, request_id))
        return self.template


class _FakeAgent:
    """假 Deep Agent，记录标识便于断言。"""

    def __init__(self, label):
        """保存标识。"""
        self.label = label


class AbDeepAgentRouterTest(unittest.TestCase):
    """路由应按桶返回 A/B 版 agent，B 版懒构建并按版本缓存。"""

    def _router(self, template=None, agent_a=None):
        """构造带假 A 版与假注册表的路由。"""
        agent_a = agent_a or _FakeAgent("A")
        return AbDeepAgentRouter(
            agent_a=agent_a,
            settings=None,
            chat_client=None,
            prompt_resolver=_FakeRegistry(template),
        )

    def test_no_ab_returns_a(self) -> None:
        """未启用 A/B（模板为 None）时恒返回 A 版。"""
        router = self._router(template=None)
        bucket, agent = router.get_agent("req-1")
        self.assertEqual(bucket, "A")
        self.assertEqual(agent.label, "A")

    def test_bucket_a_returns_a(self) -> None:
        """分桶为 A 时返回 A 版，不构建 B。"""
        router = self._router(template={"ab_bucket": "A", "version": 1})
        with patch(
            "app.agents.harness.deep_agents_runtime.build_production_agent"
        ) as builder:
            bucket, agent = router.get_agent("req-1")
        self.assertEqual(bucket, "A")
        self.assertEqual(agent.label, "A")
        builder.assert_not_called()

    def test_bucket_b_builds_b_lazily_and_caches(self) -> None:
        """分桶为 B 时懒构建 B 版（传入 B 版提示词），同一版本只构建一次。"""
        router = self._router(template={
            "ab_bucket": "B", "version": 2, "content": "B 版提示词",
        })
        with patch(
            "app.agents.harness.deep_agents_runtime.build_production_agent",
            return_value=_FakeAgent("B"),
        ) as builder:
            bucket1, agent1 = router.get_agent("req-b")
            bucket2, agent2 = router.get_agent("req-b")
        self.assertEqual(bucket1, "B")
        self.assertEqual(agent1.label, "B")
        self.assertIs(agent1, agent2)  # 缓存复用同一实例
        builder.assert_called_once()
        _, kwargs = builder.call_args
        self.assertEqual(kwargs["system_prompt"], "B 版提示词")

    def test_distinct_b_versions_built_separately(self) -> None:
        """不同 B 版本分别构建并缓存，不互相覆盖。"""
        router = self._router()
        with patch(
            "app.agents.harness.deep_agents_runtime.build_production_agent",
            side_effect=lambda *args, **kwargs: _FakeAgent(f"B-{kwargs.get('system_prompt')}"),
        ) as builder:
            router._prompt_resolver.template = {
                "ab_bucket": "B", "version": 2, "content": "v2",
            }
            _, agent_v2 = router.get_agent("req-1")
            router._prompt_resolver.template = {
                "ab_bucket": "B", "version": 3, "content": "v3",
            }
            _, agent_v3 = router.get_agent("req-1")
        self.assertIsNot(agent_v2, agent_v3)
        self.assertEqual(builder.call_count, 2)


if __name__ == "__main__":
    unittest.main()
