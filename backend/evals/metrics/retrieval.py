"""检索类指标：路由准确率、个例/原文块命中、Hit@k、Recall、MRR、拒答判定。

所有函数输入均为 EvaluationCaseResult 列表（结果对象内已含期望值快照）。
"""

from __future__ import annotations

from ..schemas.dataset import EvaluationCaseResult


def route_accuracy(results: list[EvaluationCaseResult]) -> float:
    """路由准确率：期望路由与实际路由一致的比例（期望为空视为命中）。"""
    total = max(1, len(results))
    hits = sum(
        1
        for item in results
        if not item.expected_route or item.actual_route == item.expected_route
    )
    return round(hits / total, 4)


def case_hit_rate(results: list[EvaluationCaseResult]) -> float:
    """个例命中率：返回个例与期望个例存在交集的比例（期望为空视为命中）。"""
    total = max(1, len(results))
    hits = sum(
        1
        for item in results
        if not item.expected_case_codes
        or (set(item.expected_case_codes) & set(item.actual_case_codes))
    )
    return round(hits / total, 4)


def chunk_hit_rate(results: list[EvaluationCaseResult]) -> float:
    """原文块命中率：返回块与期望块存在交集的比例（期望为空视为命中）。"""
    total = max(1, len(results))
    hits = sum(
        1
        for item in results
        if not item.expected_chunk_ids
        or (set(item.expected_chunk_ids) & set(item.actual_chunk_ids))
    )
    return round(hits / total, 4)


def _first_hit_rank(
    expected: set[str],
    actual: list[str],
) -> int | None:
    """返回第一个期望项在返回列表中的 1 基序号；未命中返回 None。"""
    for index, item in enumerate(actual, 1):
        if item in expected:
            return index
    return None


def hit_at_k(results: list[EvaluationCaseResult], k: int = 3) -> float:
    """Hit@k：期望个例/块出现在返回前 k 位的比例。"""
    total = max(1, len(results))
    hits = 0
    for item in results:
        expected = set(item.expected_chunk_ids) or set(item.expected_case_codes)
        if not expected:
            hits += 1
            continue
        rank = _first_hit_rank(expected, item.actual_chunk_ids or item.actual_case_codes)
        if rank is not None and rank <= k:
            hits += 1
    return round(hits / total, 4)


def recall_at_k(results: list[EvaluationCaseResult], k: int = 5) -> float:
    """Recall@k：返回前 k 位覆盖期望项的比例（按样例平均）。"""
    total = max(1, len(results))
    recall_sum = 0.0
    for item in results:
        expected = set(item.expected_chunk_ids) or set(item.expected_case_codes)
        if not expected:
            recall_sum += 1.0
            continue
        actual = item.actual_chunk_ids or item.actual_case_codes
        covered = sum(1 for value in expected if value in actual[:k])
        recall_sum += covered / len(expected)
    return round(recall_sum / total, 4)


def mrr(results: list[EvaluationCaseResult], k: int = 5) -> float:
    """MRR@k：首个命中项的倒数秩均值。"""
    total = max(1, len(results))
    reciprocal = 0.0
    for item in results:
        expected = set(item.expected_chunk_ids) or set(item.expected_case_codes)
        if not expected:
            reciprocal += 1.0
            continue
        rank = _first_hit_rank(expected, item.actual_chunk_ids or item.actual_case_codes)
        if rank is not None and rank <= k:
            reciprocal += 1.0 / rank
    return round(reciprocal / total, 4)


def evidence_id_hit_rate(results: list[EvaluationCaseResult]) -> float:
    """证据 ID 命中率：期望原文块被返回的比例（有块期望的样例才计入）。"""
    scoped = [item for item in results if item.expected_chunk_ids]
    if not scoped:
        return 1.0
    hits = sum(
        1
        for item in scoped
        if set(item.expected_chunk_ids) & set(item.actual_chunk_ids)
    )
    return round(hits / len(scoped), 4)


def no_result_accuracy(results: list[EvaluationCaseResult]) -> float:
    """无结果判定准确率：期望无结果时实际无结果，期望有结果时实际有结果。"""
    total = max(1, len(results))
    hits = sum(
        1
        for item in results
        if (not item.expected_case_codes and not item.expected_chunk_ids)
        == item.no_result
    )
    return round(hits / total, 4)
