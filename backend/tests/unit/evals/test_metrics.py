"""评测指标函数测试（检索类 + 回答类）。"""

from __future__ import annotations

import unittest

from evals.metrics.answer import (
    abstention_accuracy,
    citation_support_rate,
    forbidden_claim_count,
    required_fact_coverage,
)
from evals.metrics.retrieval import (
    case_hit_rate,
    evidence_id_hit_rate,
    hit_at_k,
    mrr,
    route_accuracy,
)
from evals.schemas.dataset import EvaluationCaseResult


def _result(**overrides: object) -> EvaluationCaseResult:
    """构造一个默认空结果，可按需覆盖字段。"""
    defaults: dict[str, object] = {
        "case_id": "c1",
        "category": "检索",
        "question": "q",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-07-03"],
        "expected_chunk_ids": ["chunk-1"],
        "required_facts": ["303"],
    }
    defaults.update(overrides)
    return EvaluationCaseResult(**defaults)


class TestRetrievalMetrics(unittest.TestCase):
    """检索类指标计算正确性。"""

    def test_route_accuracy(self) -> None:
        """路由准确率：期望与实际一致才计命中。"""
        results = [
            _result(actual_route="hybrid"),
            _result(actual_route="agent_loop"),
        ]
        self.assertEqual(route_accuracy(results), 0.5)

    def test_case_hit_rate_intersection(self) -> None:
        """个例命中率：期望与返回有交集即命中。"""
        results = [
            _result(actual_case_codes=["2025-07-03", "2025-07-01"]),
            _result(actual_case_codes=["2025-01-01"]),
        ]
        self.assertEqual(case_hit_rate(results), 0.5)

    def test_hit_at_k_and_mrr(self) -> None:
        """Hit@k 与 MRR 按返回顺序计算。"""
        results = [
            _result(actual_chunk_ids=["chunk-2", "chunk-1", "chunk-3"]),
            _result(actual_chunk_ids=["chunk-9"]),
        ]
        self.assertEqual(hit_at_k(results, 3), 0.5)
        # 第一个样例首个命中的 rank=2 -> 1/2；第二个样例未命中 -> 0
        self.assertEqual(mrr(results, 5), 0.25)

    def test_evidence_id_hit_rate_scoped(self) -> None:
        """证据 ID 命中率只统计有块期望的样例。"""
        results = [
            _result(actual_chunk_ids=["chunk-1"]),
            _result(case_id="c2", expected_chunk_ids=[], actual_chunk_ids=[]),
        ]
        self.assertEqual(evidence_id_hit_rate(results), 1.0)


class TestAnswerMetrics(unittest.TestCase):
    """回答类指标计算正确性。"""

    def test_required_fact_coverage(self) -> None:
        """必含事实覆盖率按样例平均。"""
        results = [
            _result(answer="最大降水量为303毫米"),
            _result(answer="未提及数值"),
        ]
        self.assertEqual(required_fact_coverage(results), 0.5)

    def test_citation_support_rate_only_cited(self) -> None:
        """引用支持率只统计带引用的回答。"""
        results = [
            _result(answer="依据[C1]得出", cited_evidence_ids=["C1"]),
            _result(answer="依据[C2]得出", cited_evidence_ids=["C1"]),
            _result(answer="无引用回答"),
        ]
        self.assertEqual(citation_support_rate(results), 0.5)

    def test_abstention_accuracy(self) -> None:
        """拒答准确率只统计期望无结果的样例。"""
        results = [
            _result(category="故障", expected_case_codes=[], expected_chunk_ids=[], actual_case_codes=[], abstained=True),
            _result(category="故障", expected_case_codes=[], expected_chunk_ids=[], actual_case_codes=[], abstained=False),
            _result(category="检索", expected_case_codes=["2025-07-03"], abstained=False),
        ]
        self.assertEqual(abstention_accuracy(results), 0.5)

    def test_forbidden_claim_count(self) -> None:
        """禁止结论计数。"""
        results = [
            _result(forbidden_claims=["2月19"], answer="涉及2月19日"),
            _result(forbidden_claims=["2月19"], answer="未涉及"),
        ]
        self.assertEqual(forbidden_claim_count(results), 1)


if __name__ == "__main__":
    unittest.main()
