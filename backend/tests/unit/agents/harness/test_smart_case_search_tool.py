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

from app.agents.harness.deep_agents_runtime import (
    _trim_scm_result_for_agent,
    build_runtime_tools,
)
from app.agents.harness.progress_bridge import get_progress_sink, reset_progress_sink, set_progress_sink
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


class TestTrimScmResultForAgent(unittest.TestCase):
    """P1：喂给相似个例子 Agent 的匹配结果精简视图。"""

    def _full_result(self) -> dict:
        """构造带大字段的完整匹配结果（模拟 SmartCaseMatchResponse.model_dump）。"""
        return {
            "run_id": "run-1",
            "status": "completed",
            "query_summary": {"disaster_types": ["暴雨"]},
            "matched_cases": [
                {
                    "case_id": "c1",
                    "rank": 1,
                    "title": "7月2-3日分散性暴雨天气过程",
                    "date_range": "2025-07-02 ~ 2025-07-03",
                    "disaster_types": ["暴雨"],
                    "affected_areas": ["晋城"],
                    "source_pdf": "2025年7月.pdf",
                    "retrieval_score": 0.87,
                    "score_breakdown": {"structured": 0.9, "semantic": 0.8},
                    "match_reasons": ["灾种一致", "区域一致"],
                    "key_references": [{"text": "参考经验1", "evidence_chunk_ids": ["x1"]}],
                    "key_differences": ["强度更高"],
                    "similarities": ["同为暖区暴雨"],
                    "reference_source": "llm_valid",
                    "reference_status": "called",
                    # 以下为大字段，P1 应裁掉：
                    "evidence_images": [{"url": "https://long-url/image1.png", "caption": "图1"}],
                    "supplemental_images": [{"url": "https://long-url/image2.png"}],
                    "dimension_scores": {"降水": 0.95},
                    "metric_scores": {"小时雨强": 0.8},
                    "dimension_profile": {"关键特征": "长文本" * 50},
                    "missing_metrics": ["极端降水"],
                    "historical_warnings": ["历史预警"],
                    "score_notes": "分数说明",
                    "mechanism_score": 0.9,
                    "intensity_score": 0.8,
                }
            ],
            "forecast_summary": {"similarity_assessment": "相似", "main_risk": "山洪"},
            "forecast_tips": [{"text": "关注山区"}],
            "warnings": [],
        }

    def test_keeps_display_fields_and_drops_big_fields(self) -> None:
        """保留前端三段式展示字段，裁掉图片/维度诊断等大字段。"""
        trimmed = _trim_scm_result_for_agent(self._full_result())
        case = trimmed["matched_cases"][0]
        # 展示字段必须保留
        for key in ("case_id", "rank", "title", "date_range", "disaster_types",
                    "affected_areas", "source_pdf", "retrieval_score",
                    "score_breakdown", "match_reasons", "key_references",
                    "key_differences", "similarities", "reference_source",
                    "reference_status"):
            self.assertIn(key, case, f"展示字段 {key} 不应被裁掉")
        # 大字段必须被裁掉
        for key in ("evidence_images", "supplemental_images", "dimension_scores",
                    "metric_scores", "dimension_profile", "missing_metrics",
                    "historical_warnings", "score_notes", "mechanism_score",
                    "intensity_score"):
            self.assertNotIn(key, case, f"大字段 {key} 应被裁掉")
        # 顶层结构化字段保留
        self.assertEqual(trimmed["forecast_summary"]["main_risk"], "山洪")
        self.assertEqual(trimmed["forecast_tips"][0]["text"], "关注山区")
        self.assertEqual(trimmed["status"], "completed")

    def test_empty_matched_cases_stays_empty(self) -> None:
        """无匹配结果时不崩溃，matched_cases 保持空列表。"""
        trimmed = _trim_scm_result_for_agent({
            "run_id": "run-0", "status": "degraded",
            "query_summary": {}, "matched_cases": [],
            "forecast_summary": {}, "forecast_tips": [], "warnings": ["不足"],
        })
        self.assertEqual(trimmed["matched_cases"], [])
        self.assertEqual(trimmed["warnings"], ["不足"])

    def test_non_dict_case_skipped(self) -> None:
        """脏数据（非 dict 个例）应被跳过而不是崩溃。"""
        trimmed = _trim_scm_result_for_agent({
            "run_id": "run-0", "status": "completed",
            "query_summary": {}, "matched_cases": ["junk", {"title": "ok", "rank": 1}],
            "forecast_summary": {}, "forecast_tips": [], "warnings": [],
        })
        self.assertEqual(len(trimmed["matched_cases"]), 1)
        self.assertEqual(trimmed["matched_cases"][0]["title"], "ok")


class TestToolReturnsTrimmedResult(unittest.TestCase):
    """P1：smart_case_match_search 工具调用返回精简后的匹配结果。"""

    def _tool(self):
        """构建运行时工具并返回 smart_case_match_search（依赖全部 mock）。"""
        tools = build_runtime_tools(
            _settings(),
            embedding_client=MagicMock(),
            retriever=MagicMock(),
            reranker=MagicMock(),
        )
        return {tool.name: tool for tool in tools}["smart_case_match_search"]

    def test_invoke_returns_trimmed_matched_cases(self) -> None:
        """工具返回的 matched_cases 应已裁掉图片/维度诊断字段。"""
        full = TestTrimScmResultForAgent()._full_result()
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            agent_cls.return_value.run.return_value.model_dump.return_value = full
            tool = self._tool()
            result = tool.invoke({"raw_query": "晋东南暖区暴雨"})
        case = result["matched_cases"][0]
        self.assertIn("title", case)
        self.assertNotIn("evidence_images", case)
        self.assertNotIn("dimension_scores", case)
        # 顶层结构化字段透传保留
        self.assertEqual(result["forecast_summary"]["main_risk"], "山洪")


if __name__ == "__main__":
    unittest.main()

class TestSmartCaseMatchSearchToolProgressBridge(unittest.TestCase):
    """smart_case_match_search 工具应把上下文进度回调透传给 agent.run。"""

    def setUp(self) -> None:
        """记录重置令牌，确保测试结束恢复上下文。"""
        self._token = None

    def tearDown(self) -> None:
        """恢复进度回调上下文，避免污染其它用例。"""
        if self._token is not None:
            reset_progress_sink(self._token)

    def test_passes_progress_sink_to_agent_run(self) -> None:
        """设置上下文 sink 后，工具调用应把同一回调传给 SmartCaseMatchAgent.run。"""
        captured: list[dict] = []

        def on_progress(snapshot: dict) -> None:
            captured.append(snapshot)

        self._token = set_progress_sink(on_progress)
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            tools = build_runtime_tools(
                _settings(),
                embedding_client=MagicMock(),
                retriever=MagicMock(),
                reranker=MagicMock(),
            )
            tool = {t.name: t for t in tools}["smart_case_match_search"]
            tool.invoke({"raw_query": "晋东南极端暖区暴雨"})
            self.assertIs(
                agent_cls.return_value.run.call_args.kwargs["on_progress"],
                on_progress,
            )

    def test_without_sink_passes_none(self) -> None:
        """未设置上下文 sink 时透传 None，工具不应崩溃。"""
        self._token = set_progress_sink(None)
        with patch("app.agents.harness.deep_agents_runtime.SmartCaseMatchAgent") as agent_cls, \
             patch("app.agents.harness.deep_agents_runtime.PgMilvusDataStore") as _store_cls:
            tools = build_runtime_tools(
                _settings(),
                embedding_client=MagicMock(),
                retriever=MagicMock(),
                reranker=MagicMock(),
            )
            tool = {t.name: t for t in tools}["smart_case_match_search"]
            tool.invoke({"raw_query": "晋东南极端暖区暴雨"})
            self.assertIsNone(agent_cls.return_value.run.call_args.kwargs["on_progress"])

