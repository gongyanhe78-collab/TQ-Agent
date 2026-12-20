"""LLM 服务：候选重排 / 逐例提炼 / 跨个例综合的解析与降级。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.llm.llm_service import SmartCaseLlmService
from app.agents.smart_case_match.matching.normalize import normalize_query

from .fakes import FakeChatClient, tool_call_response


def _candidate(case_id: str) -> dict:
    """候选个例字典。"""
    return {
        "case_id": case_id,
        "title": f"过程{case_id}",
        "date_range": "2025年7月",
        "disaster_types": ["暴雨"],
        "affected_areas": ["晋南"],
        "retrieval_score": 0.8,
        "score_breakdown": {"disaster": 0.9, "area": 0.8, "temporal": 0.7},
        "structured_reasons": ["灾害类型高度相关"],
        "semantic_evidence": [],
    }


class TestLlmService(unittest.TestCase):
    """LLM 任务封装。"""

    def test_rerank_parses_tool_call(self) -> None:
        """rerank 解析 tool_calls 并返回有序 case_id 与评估字典。"""
        chat = FakeChatClient({
            "candidate_llm_rerank": lambda messages, tools: tool_call_response(
                "candidate_llm_rerank",
                {
                    "ordered_case_ids": ["c2", "c1"],
                    "candidate_assessments": [
                        {"case_id": "c1", "dimension_scores": {"mechanism": 0.7}},
                        {"case_id": "c2", "dimension_scores": {"mechanism": 0.9}},
                    ],
                },
            )
        })
        service = SmartCaseLlmService(chat)
        query = normalize_query({"disaster_types": ["暴雨"]})
        ordered, assessments, status = service.rerank(query, [_candidate("c1"), _candidate("c2")])
        self.assertEqual(status, "called")
        self.assertEqual(ordered, ["c2", "c1"])
        self.assertIn("c1", assessments)
        self.assertIn("c2", assessments)

    def test_extract_case_reference_valid(self) -> None:
        """逐例提炼返回带证据 chunk 的参考点。"""
        case = {
            "case_id": "c1",
            "title": "2025年7月暴雨",
            "date_range": "2025年7月2日-3日",
            "disaster_types": ["暴雨"],
            "affected_areas": ["晋南"],
            "relevant_chunks": [{"chunk_id": "chunk-c1-1", "content": "最大小时雨强 67.8mm/h。"}],
            "historical_warnings": [],
            "structured_reasons": ["灾害类型高度相关"],
        }
        chat = FakeChatClient({
            "case_reference_": lambda messages, tools: tool_call_response(
                "case_reference_c1",
                {
                    "match_reasons": ["灾种一致"],
                    "reference_points": [{
                        "text": "该配置下小时雨强明显，需关注短时强降水。",
                        "evidence_chunk_ids": ["chunk-c1-1"],
                    }],
                    "similarities": ["历史过程同样以短时强降水为主"],
                    "differences": ["历史持续时间较短"],
                    "warning_references": [],
                },
            )
        })
        service = SmartCaseLlmService(chat)
        query = normalize_query({"disaster_types": ["暴雨"]})
        reference, status = service.extract_case_reference(query, case)
        self.assertEqual(status, "called")
        self.assertEqual(reference["reference_source"], "llm_valid")
        self.assertTrue(reference["reference_points"])
        self.assertEqual(reference["reference_points"][0]["evidence_chunk_ids"], ["chunk-c1-1"])

    def test_synthesize_valid_tips(self) -> None:
        """综合研判返回摘要与 3 条证据完整提示。"""
        references = [{
            "case_id": "c1",
            "case_title": "2025年7月暴雨",
            "reference_source": "llm_valid",
            "reference_points": [{"text": "小时雨强明显", "evidence_chunk_ids": ["chunk-c1-1"]}],
            "match_reasons": ["灾种一致"],
        }]
        chat = FakeChatClient({
            "cross_case_synthesis": lambda messages, tools: tool_call_response(
                "cross_case_synthesis",
                {
                    "forecast_summary": {
                        "similarity_assessment": "灾种一致",
                        "core_features": ["降水强度接近"],
                        "main_risk": "关注次生风险",
                        "confidence": 0.7,
                        "support_case_ids": ["c1"],
                    },
                    "forecast_tips": [{
                        "priority": 1,
                        "focus_object": "关注未来24小时降水",
                        "possible_bias": "量级可能偏小",
                        "suggested_action": "加密监测并发布预警",
                        "support_case_ids": ["c1"],
                        "evidence_chunk_ids": ["chunk-c1-1"],
                        "consensus_level": "单个例提示",
                        "confidence": 0.7,
                    }],
                },
            )
        })
        service = SmartCaseLlmService(chat)
        query = normalize_query({"disaster_types": ["暴雨"]})
        synthesis, status = service.synthesize(query, references)
        self.assertEqual(status, "called")
        self.assertIn("similarity_assessment", synthesis["forecast_summary"])
        self.assertTrue(synthesis["forecast_tips"])
        self.assertEqual(synthesis["forecast_tips"][0]["support_case_ids"], ["c1"])

    def test_fallback_when_chat_fails(self) -> None:
        """chat 抛异常时逐例提炼降级为规则兜底。"""
        case = {
            "case_id": "c1",
            "title": "2025年7月暴雨",
            "date_range": "2025年7月2日-3日",
            "disaster_types": ["暴雨"],
            "affected_areas": ["晋南"],
            "relevant_chunks": [{"chunk_id": "chunk-c1-1", "content": "最大小时雨强 67.8mm/h。"}],
            "historical_warnings": [],
            "structured_reasons": ["灾害类型高度相关"],
        }
        service = SmartCaseLlmService(FakeChatClient(available=True, fail=True))
        query = normalize_query({"disaster_types": ["暴雨"]})
        reference, status = service.extract_case_reference(query, case)
        self.assertEqual(status, "failed")
        self.assertEqual(reference["reference_source"], "rule_fallback")
        # 规则兜底必须从正文提取到可溯源参考点。
        self.assertTrue(reference["reference_points"])


if __name__ == "__main__":
    unittest.main()
