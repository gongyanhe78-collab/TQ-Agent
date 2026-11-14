"""smart_case_match_search 工具参数签名单元测试（metric_descriptions 透传）。

背景：工具函数签名曾缺失 metric_descriptions 参数，而 args_schema
（SmartCaseMatchRequest）包含该字段；子 Agent 的 LLM 按 schema 传参时触发
`unexpected keyword argument`，导致相似个例匹配链路整体 ERROR 并降级。
本组用例锁定：无论 LLM 传不传 metric_descriptions，工具调用都不应崩溃，
且字段正确透传到 SmartCaseMatchRequest。
"""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.harness.deep_agents_runtime import build_runtime_tools
from app.core.config import Settings


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


class TestSmartCaseMatchSearchTool(unittest.TestCase):
    """smart_case_match_search 工具参数绑定契约。"""

    def _tool(self):
        """构建运行时工具并返回 smart_case_match_search（依赖全部 mock，避免真实连接）。"""
        tools = build_runtime_tools(
            _settings(),
            embedding_client=MagicMock(),
            retriever=MagicMock(),
            reranker=MagicMock(),
        )
        by_name = {tool.name: tool for tool in tools}
        self.assertIn("smart_case_match_search", by_name)
        return by_name["smart_case_match_search"]

    def test_accepts_metric_descriptions_arg(self) -> None:
        """LLM 按 schema 传入 metric_descriptions 时不应崩溃，字段应透传到请求。"""
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            tool = self._tool()
            result = tool.invoke({
                "raw_query": "晋东南极端暖区暴雨",
                "disaster_types": ["暴雨"],
                "affected_areas": ["晋东南"],
                "metric_descriptions": {"暴雨": "累计降水量普遍100-200mm"},
            })
            # 工具调用不抛异常（修复前此处 TypeError）。
            self.assertIsNotNone(result)
            request = agent_cls.return_value.run.call_args.args[0]
            self.assertEqual(
                request.metric_descriptions,
                {"暴雨": "累计降水量普遍100-200mm"},
            )

    def test_without_metric_descriptions_defaults_empty(self) -> None:
        """不传 metric_descriptions 时默认空 dict，行为与修复前一致。"""
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            tool = self._tool()
            tool.invoke({"raw_query": "晋南暴雨有没有类似历史过程"})
            request = agent_cls.return_value.run.call_args.args[0]
            self.assertEqual(request.metric_descriptions, {})

    def test_accepts_progress_id_arg(self) -> None:
        """schema 含 progress_id 且带默认值，langchain 会把它补进 kwargs；
        函数签名缺失该参数会导致任意调用崩溃（unexpected keyword argument），
        此处锁定签名已补齐 progress_id 并能透传。"""
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            tool = self._tool()
            # 即使输入里没有 progress_id，langchain 也会按 schema 默认值补传。
            tool.invoke({"raw_query": "晋东南极端暖区暴雨"})
            request = agent_cls.return_value.run.call_args.args[0]
            self.assertEqual(request.progress_id, "")
            # 显式传入时透传。
            tool.invoke({"raw_query": "晋东南极端暖区暴雨", "progress_id": "page-1"})
            request = agent_cls.return_value.run.call_args.args[0]
            self.assertEqual(request.progress_id, "page-1")


if __name__ == "__main__":
    unittest.main()
