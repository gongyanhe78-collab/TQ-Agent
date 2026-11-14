"""8 节点工作流：单个节点的状态流转与 node_status 记录。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.workflow.nodes import SmartCaseGraphNodes

from .fakes import FakeChatClient, FakeDataStore, FakeEmbeddingClient, FakeRerankClient, default_chat_handlers
from .fixtures import build_cases, build_chunks, build_images


def _make_nodes() -> tuple[SmartCaseGraphNodes, FakeDataStore]:
    """构造节点对象与共享 store。"""
    store = FakeDataStore(build_cases(), build_chunks(), build_images())
    embedding = FakeEmbeddingClient(available=True)
    rerank = FakeRerankClient(available=True)
    chat = FakeChatClient(default_chat_handlers(build_cases()), available=True)
    from app.agents.smart_case_match.llm.llm_service import SmartCaseLlmService
    llm = SmartCaseLlmService(chat)
    return SmartCaseGraphNodes(store, embedding, rerank, llm), store


def _state() -> dict:
    """初始状态。"""
    return {
        "run_id": "test-run",
        "client_progress_id": "",
        "request": {
            "disaster_types": ["暴雨"],
            "affected_areas": ["晋南"],
            "raw_query": "晋南这次暴雨过程像历史上哪几次？",
            "diversity_mode": "moderate",
            "include_images": True,
        },
        "warnings": [],
        "node_status": {},
        "deadline_monotonic": None,
    }


class TestNodes(unittest.TestCase):
    """节点行为。"""

    def test_normalize_input_node(self) -> None:
        """normalize_input：生成 query 与全量个例，记录 node_status。"""
        nodes, _ = _make_nodes()
        out = nodes.normalize_input(_state())
        self.assertIn("query", out)
        self.assertEqual(out["query"]["top_n"], 3)
        self.assertEqual(len(out["all_cases"]), 20)
        self.assertIn("normalize_input", out["node_status"])

    def test_structured_recall_node(self) -> None:
        """structured_recall：产出结构化候选。"""
        nodes, _ = _make_nodes()
        state = _state()
        state["query"] = nodes.normalize_input(state)["query"]
        state["all_cases"] = build_cases()
        out = nodes.structured_recall(state)
        self.assertTrue(out["candidate_cases"])
        self.assertIn("structured_recall", out["node_status"])

    def test_semantic_supplement_node(self) -> None:
        """semantic_supplement：融合语义分并做 rerank。"""
        nodes, _ = _make_nodes()
        state = _state()
        state["query"] = nodes.normalize_input(state)["query"]
        state["all_cases"] = build_cases()
        state["candidate_cases"] = nodes.structured_recall(state)["candidate_cases"]
        out = nodes.semantic_supplement(state)
        self.assertTrue(out["candidate_cases"])
        self.assertTrue(any(item.get("semantic_available") for item in out["candidate_cases"]))
        self.assertIn("semantic_supplement", out["node_status"])

    def test_rank_and_select_node_top3(self) -> None:
        """rank_and_select：固定选出最多 3 个入选个例。"""
        nodes, _ = _make_nodes()
        state = _state()
        state["query"] = nodes.normalize_input(state)["query"]
        state["all_cases"] = build_cases()
        state["candidate_cases"] = nodes.structured_recall(state)["candidate_cases"]
        state["candidate_cases"] = nodes.semantic_supplement(state)["candidate_cases"]
        out = nodes.rank_and_select(state)
        self.assertLessEqual(len(out["selected_cases"]), 3)
        self.assertIn("rank_and_select", out["node_status"])

    def test_enrich_cases_node(self) -> None:
        """enrich_cases：入选个例带正文、预警与图片。"""
        nodes, store = _make_nodes()
        state = _state()
        state["query"] = nodes.normalize_input(state)["query"]
        state["all_cases"] = build_cases()
        state["candidate_cases"] = nodes.structured_recall(state)["candidate_cases"]
        state["candidate_cases"] = nodes.semantic_supplement(state)["candidate_cases"]
        state["selected_cases"] = nodes.rank_and_select(state)["selected_cases"]
        out = nodes.enrich_cases(state)
        for case in out["enriched_cases"]:
            self.assertIn("case_context", case)
            self.assertIn("historical_warnings", case)
            self.assertIn("evidence_images", case)
        self.assertIn("enrich_cases", out["node_status"])

    def test_assemble_result_no_audit(self) -> None:
        """assemble_result：响应不含 audit，matched_cases 固定 top3。"""
        nodes, _ = _make_nodes()
        state = _state()
        state["query"] = nodes.normalize_input(state)["query"]
        state["all_cases"] = build_cases()
        state["candidate_cases"] = nodes.structured_recall(state)["candidate_cases"]
        state["candidate_cases"] = nodes.semantic_supplement(state)["candidate_cases"]
        state["selected_cases"] = nodes.rank_and_select(state)["selected_cases"]
        state["enriched_cases"] = nodes.enrich_cases(state)["enriched_cases"]
        state["case_references"] = []
        state["forecast_summary"] = {"similarity_assessment": "相似", "core_features": ["a"], "main_risk": "b"}
        state["forecast_tips"] = []
        out = nodes.assemble_result(state)
        final = out["final_output"]
        self.assertNotIn("audit", final)
        self.assertLessEqual(len(final["matched_cases"]), 3)
        self.assertEqual(final["run_id"], "test-run")


if __name__ == "__main__":
    unittest.main()