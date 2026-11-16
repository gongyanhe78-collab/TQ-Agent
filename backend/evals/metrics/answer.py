"""回答类指标：必含事实覆盖、引用支持率、拒答准确率、禁止结论检查。"""

from __future__ import annotations

import re

from ..schemas.dataset import EvaluationCaseResult

# 回答中的引用编号格式：[C1] [P2] [R1] [I3]，兼容英文方括号。
_CITATION_PATTERN = re.compile(r"[\[（]([RPIC]\d+)[\]）]")


def required_fact_coverage(results: list[EvaluationCaseResult]) -> float:
    """必含事实覆盖率：回答包含每条 required_fact 的比例（按样例平均）。"""
    scoped = [item for item in results if item.required_facts]
    if not scoped:
        return 1.0
    coverage = 0.0
    for item in scoped:
        matched = sum(
            1 for fact in item.required_facts if fact.casefold() in item.answer.casefold()
        )
        coverage += matched / len(item.required_facts)
    return round(coverage / len(scoped), 4)


def citation_support_rate(results: list[EvaluationCaseResult]) -> float:
    """引用支持率：回答中的引用编号全部落在返回证据内的比例。

    仅统计有引用的回答；无引用的回答不计入分母。
    """
    scoped = [item for item in results if _CITATION_PATTERN.search(item.answer)]
    if not scoped:
        return 1.0
    supported = 0
    for item in scoped:
        cited = set(_CITATION_PATTERN.findall(item.answer))
        available = set(item.cited_evidence_ids)
        if cited and cited <= available:
            supported += 1
    return round(supported / len(scoped), 4)


def abstention_accuracy(results: list[EvaluationCaseResult]) -> float:
    """拒答准确率：期望无结果时回答为拒答/无结果的比例。"""
    scoped = [
        item
        for item in results
        if not item.expected_case_codes and not item.expected_chunk_ids
    ]
    if not scoped:
        return 1.0
    hits = sum(1 for item in scoped if item.abstained or item.no_result)
    return round(hits / len(scoped), 4)


def forbidden_claim_count(results: list[EvaluationCaseResult]) -> int:
    """禁止结论出现次数：回答包含 forbidden_claims 中任意片段的样例数。"""
    return sum(
        1
        for item in results
        if any(claim.casefold() in item.answer.casefold() for claim in item.forbidden_claims)
    )
