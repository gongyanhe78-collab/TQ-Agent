"""相似个例 LLM 任务失败时的规则降级结果生成。

以 Mixin 提供给 SmartCaseLlmService，保持原有方法调用方式不变。
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..matching.dimension_profiles import resolve_dimension_profile
from .text_quality import (
    build_evidence_bounded_reason,
    filter_specific_match_reasons,
    make_transferable_reference,
    normalize_business_text,
)


def _clean_summary(value: Any, references: list[dict[str, Any]]) -> dict[str, Any]:
    """清洗综合摘要，把内部标识替换为个例名称，避免向业务用户泄露内部ID。"""
    if not isinstance(value, dict):
        return {
            "similarity_assessment": "",
            "core_features": [],
            "main_risk": "",
            "confidence": 0.0,
            "support_case_ids": [],
        }
    return {
        "similarity_assessment": _replace_internal_identifiers(
            normalize_business_text(value.get("similarity_assessment"), 400), references
        ),
        "core_features": [
            _replace_internal_identifiers(normalize_business_text(item, 180), references)
            for item in (value.get("core_features") or [])[:2]
            if normalize_business_text(item, 180)
        ],
        "main_risk": _replace_internal_identifiers(
            normalize_business_text(value.get("main_risk"), 300), references
        ),
        "confidence": max(0.0, min(1.0, float(value.get("confidence") or 0.0))),
        "support_case_ids": [
            str(item) for item in (value.get("support_case_ids") or []) if str(item)
        ],
    }


def _public_summary_text(value: Any, references: list[dict[str, Any]], limit: int) -> str:
    """生成用户可见的核心特征摘要文本。"""
    text = normalize_business_text(value, limit)
    return _replace_internal_identifiers(text, references)


def _replace_internal_identifiers(value: Any, references: list[dict[str, Any]]) -> str:
    """把 case_id / chunk_id 等内部标识替换为个例名称。"""
    text = str(value or "")
    for reference in references:
        case_id = str(reference.get("case_id") or "")
        case_title = str(reference.get("case_title") or reference.get("title") or case_id)
        text = text.replace(case_id, case_title)
    # 兜底清除形如 c-xxx / chunk-xxx 的标识片段。
    text = re.sub(r"\b(?:case|chunk)[-_][0-9a-zA-Z]+", "对应历史个例", text)
    return text


def _consensus_label(case_count: int) -> str:
    """按支持个例数量计算共识标签。"""
    if case_count >= 3:
        return "多数个例共同支持"
    if case_count == 2:
        return "部分个例支持"
    return "单个例提示"


def _prioritize_forecast_tips(tips: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 priority 升序稳定排序预报提示。"""
    return sorted(tips, key=lambda item: (int(item.get("priority") or 0), item.get("tip_id") or ""))


class LlmFallbackMixin:
    """模型不可用或校验失败时的规则兜底方法。"""

    def _fallback_case_reference(
        self,
        query: dict[str, Any],
        case: dict[str, Any],
    ) -> dict[str, Any]:
        """模型不可用时，从含数值和业务关键词的原句生成可溯源参考。"""
        dimension_profile = resolve_dimension_profile(query)
        signal_terms = list(dimension_profile.get("signal_terms") or [])
        query_context = json.dumps(query, ensure_ascii=False)
        case_context = " ".join([
            str(case.get("title") or ""),
            " ".join(str(item.get("content") or "") for item in case.get("relevant_chunks") or []),
        ])
        points = []
        for chunk in case.get("relevant_chunks") or []:
            sentences = re.split(r"(?<=[。；！？])", str(chunk.get("content") or ""))
            for sentence in sentences:
                text = sentence.strip()
                if len(text) < 12:
                    continue
                if re.search(r"\d", text) or any(term in text for term in signal_terms):
                    cleaned = make_transferable_reference(text, 180)
                    if cleaned:
                        points.append({"text": cleaned, "evidence_chunk_ids": [str(chunk.get("chunk_id") or "")]})
                if len(points) >= 4:
                    break
            if len(points) >= 4:
                break
        reasons = filter_specific_match_reasons(
            list(case.get("llm_match_reasons") or case.get("structured_reasons") or []),
            f"{query_context} {case_context}",
            [term for term in signal_terms if term in query_context and term in case_context],
            limit=2,
            text_limit=80,
        )
        if not reasons:
            reasons = [build_evidence_bounded_reason(query_context, case_context, signal_terms, 80)]
        return {
            "case_id": str(case.get("case_id") or ""),
            "reference_source": "rule_fallback",
            "match_reasons": reasons,
            "reference_points": points,
            "similarities": [
                normalize_business_text(item, 180)
                for item in list(case.get("llm_match_reasons") or case.get("structured_reasons") or [])[:4]
            ],
            "differences": ["当前资料不足以自动判定该历史个例与新过程的关键差异，需结合最新实况人工核对。"],
            "warning_references": [str(item.get("text") or "") for item in case.get("historical_warnings") or []][:3],
        }

    @staticmethod
    def _fallback_summary(references: list[dict[str, Any]]) -> dict[str, Any]:
        """综合模型失败时生成保守的核心结论摘要。"""
        case_ids = [str(item.get("case_id") or "") for item in references if item.get("case_id")]
        first_points = [
            str((item.get("reference_points") or [{}])[0].get("text") or "")
            for item in references if item.get("reference_points")
        ]
        return {
            "similarity_assessment": f"当前仅完成规则化综合，已参考 {len(case_ids)} 个历史个例，结论置信度需下调。",
            "core_features": [_public_summary_text(item, references, 100) for item in first_points[:2] if item],
            "main_risk": "模型综合不可用时，需人工核对落区、强度和时段是否与最新实况一致。",
            "confidence": 0.5 if case_ids else 0.0,
            "support_case_ids": case_ids,
        }

    @staticmethod
    def _fallback_tips(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """综合模型失败时按逐例参考生成保守提示，不制造跨个例共识。"""
        tips = []
        for reference in references:
            points = reference.get("reference_points") or []
            if not points:
                continue
            point = points[0]
            public_point = _replace_internal_identifiers(point.get("text"), references)
            tips.append({
                "tip_id": f"tip-{len(tips) + 1}",
                "priority": len(tips) + 1,
                "text": normalize_business_text(
                    f"参考个例显示：{public_point} 建议人工核对当前过程落区、强度和时段。", 260
                ),
                "focus_object": "历史个例对应的落区、强度和时段",
                "possible_bias": "综合模型不可用，提示仅反映单个例证据。",
                "suggested_action": "结合最新实况和数值模式人工复核。",
                "support_case_ids": [str(reference.get("case_id") or "")],
                "evidence_chunk_ids": list(point.get("evidence_chunk_ids") or []),
                "consensus_level": "单个例提示",
                "confidence": 0.5,
            })
            if len(tips) >= 4:
                break
        return _prioritize_forecast_tips(tips)
