"""相似个例匹配节点的个例组装、证据筛选与图片组织辅助函数。"""

from __future__ import annotations

import re
from typing import Any

from ..infrastructure.data_store import PgMilvusDataStore
from ..matching.dimension_profiles import resolve_dimension_profile
from .node_helpers import _score_notes


MAX_PRIMARY_EVIDENCE_IMAGES = 6
MAX_SUPPLEMENTAL_IMAGES = 6
# top3 逐例 LLM 并发（A3 并行化）：从 2 提升到 3，与固定 top3 对齐
CASE_REFERENCE_MAX_WORKERS = 3
# 逐例提炼经过原始校验或协议修复后都属于有效LLM结果，不能被误计为降级。
VALID_REFERENCE_LLM_STATUSES = {"called", "called_repaired"}

# 参考经验、文字证据和图片图注共用同一套业务主题，避免仅凭同页或同 chunk 产生伪关联。
EVIDENCE_TOPIC_TERMS = {
    "降水": ("降水", "雨强", "降雨", "降水量", "累计雨量", "大暴雨", "暴雨"),
    "风": ("大风", "阵风", "雷暴大风", "风速", "风力", "风廓线"),
    "温度": ("气温", "降温", "变温", "低温", "高温", "零度线", "0℃线", "冷垫"),
    "雪": ("降雪", "积雪", "雪深", "雨雪", "暴雪", "雨夹雪", "相态"),
    "环流": (
        "500hPa", "700hPa", "850hPa", "副高", "切变", "急流", "水汽", "环流", "气压场",
        "高度场", "温度场", "槽", "脊", "阻塞高压", "冷高压", "冷空气", "气旋", "冷锋",
    ),
    "雷达": ("雷达", "回波", "组合反射率", "短时强降水"),
    "沙尘": ("沙尘", "扬沙", "浮尘", "能见度", "退偏振比"),
    "能见度": ("能见度", "浓雾", "大雾", "雾"),
    "对流": ("强对流", "雷暴", "冰雹", "对流云"),
}

# 当前查询主题允许使用的辅助证据主题，例如雪过程可由温度场和环流配置图共同支撑。
QUERY_TOPIC_COMPATIBILITY = {
    "雪": {"雪", "温度", "环流", "雷达"},
    "降水": {"降水", "环流", "雷达", "对流"},
    "风": {"风", "环流", "对流", "沙尘"},
    "温度": {"温度", "环流", "雪"},
    "环流": {"环流", "温度", "降水", "风", "雪", "对流"},
    "雷达": {"雷达", "降水", "对流", "雪"},
    "沙尘": {"沙尘", "风", "环流"},
    "能见度": {"能见度", "温度", "环流", "风"},
    "对流": {"对流", "雷达", "降水", "风", "环流"},
}


def build_matched_cases(state: dict[str, Any]) -> list[dict[str, Any]]:
    """从当前图状态构造匹配个例，供同步结果和流式阶段共同复用。"""
    reference_map = {str(item.get("case_id")): item for item in state.get("case_references") or []}
    matched_cases = []
    for case in state.get("enriched_cases") or []:
        case_id = str(case.get("case_id") or "")
        reference = reference_map.get(case_id, {})
        reasons = list(
            reference.get("match_reasons")
            or case.get("llm_match_reasons")
            or case.get("structured_reasons")
            or []
        )
        key_references, images, supplemental_images = _organize_case_evidence(
            state.get("query") or {},
            case,
            list(reference.get("reference_points") or []),
            list(case.get("evidence_images") or []),
        )
        matched_cases.append({
            "case_id": case_id,
            "rank": int(case.get("rank") or len(matched_cases) + 1),
            "title": str(case.get("title") or case_id),
            "date_range": str(case.get("date_range") or ""),
            "disaster_types": list(case.get("disaster_types") or []),
            "affected_areas": list(case.get("affected_areas") or []),
            "source_pdf": str(case.get("source_pdf") or ""),
            "retrieval_score": float(case.get("retrieval_score") or 0.0),
            "score_breakdown": {
                **dict(case.get("score_breakdown") or {}),
                "semantic": float(case.get("semantic_score") or 0.0),
                "structured": float(case.get("structured_score") or 0.0),
            },
            "mechanism_score": case.get("mechanism_score"),
            "intensity_score": case.get("intensity_score"),
            "dimension_scores": dict(case.get("dimension_scores") or {}),
            "metric_scores": dict(case.get("metric_scores") or {}),
            "missing_metrics": list(case.get("missing_metrics") or []),
            "missing_dimensions": list(case.get("missing_dimensions") or []),
            "dimension_compatibility": case.get("dimension_compatibility"),
            "dimension_raw_compatibility": case.get("dimension_raw_compatibility"),
            "dimension_coverage": case.get("dimension_coverage"),
            "dimension_profile": case.get("dimension_profile"),
            "dimension_assessment_source": case.get("dimension_assessment_source"),
            "candidate_assessment_available": bool(case.get("candidate_assessment_available")),
            "reference_source": str(reference.get("reference_source") or ""),
            "reference_status": str(reference.get("reference_status") or ""),
            "match_reasons": reasons[:4],
            "key_references": key_references,
            "key_differences": list(reference.get("differences") or []),
            "similarities": list(reference.get("similarities") or []),
            "historical_warnings": list(case.get("historical_warnings") or []),
            "evidence_images": images,
            "supplemental_images": supplemental_images,
            "score_notes": _score_notes(case),
        })
    return matched_cases


def _attach_semantic_evidence(
    store: PgMilvusDataStore,
    candidates: list[dict[str, Any]],
    query: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """同时提供语义代表片段和诊断指标片段，让候选模型能逐项深入比较。"""
    profile = resolve_dimension_profile(query or {})
    diagnostic_terms = list(dict.fromkeys([
        *(str(value) for value in profile.get("signal_terms") or []),
        *(str(value) for value in profile.get("metrics") or []),
        *(str(value) for value in (query or {}).get("disaster_types") or []),
    ]))
    result = []
    for candidate in candidates:
        evidence = []
        used_chunk_ids = set()
        for chunk_id in candidate.get("semantic_chunk_ids") or []:
            chunk = store.get_chunk(str(chunk_id))
            if not chunk:
                continue
            used_chunk_ids.add(str(chunk_id))
            evidence.append({
                "chunk_id": str(chunk_id),
                "source_pdf": str(chunk.get("source_pdf") or ""),
                "content": _diagnostic_excerpt(str(chunk.get("content") or ""), diagnostic_terms),
                "evidence_role": "semantic",
            })
        diagnostic_candidates = []
        for chunk in store.get_case_chunks(candidate):
            chunk_id = str(chunk.get("chunk_id") or "")
            if chunk_id in used_chunk_ids:
                continue
            content = str(chunk.get("content") or "")
            matched_terms = [term for term in diagnostic_terms if term and term in content]
            if not matched_terms:
                continue
            diagnostic_candidates.append((len(set(matched_terms)), chunk_id, chunk, matched_terms))
        diagnostic_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        # 每个候选最多补两段指标证据，控制输入长度的同时覆盖强度、机制和演变信息。
        for _, chunk_id, chunk, matched_terms in diagnostic_candidates[:2]:
            evidence.append({
                "chunk_id": chunk_id,
                "source_pdf": str(chunk.get("source_pdf") or ""),
                "content": _diagnostic_excerpt(str(chunk.get("content") or ""), diagnostic_terms),
                "evidence_role": "diagnostic",
                "matched_terms": list(dict.fromkeys(matched_terms))[:8],
            })
        result.append({**candidate, "semantic_evidence": evidence})
    return result


def _diagnostic_excerpt(content: str, terms: list[str], limit: int = 500) -> str:
    """优先截取包含当前灾种指标的句子，避免简单截断漏掉雨强、阵风或演变信息。"""
    sentences = [value.strip() for value in re.split(r"(?<=[。；！？])", content) if value.strip()]
    matched = [sentence for sentence in sentences if any(term and term in sentence for term in terms)]
    selected = matched[:3] or sentences[:2]
    return "".join(selected)[:limit]


def _organize_case_evidence(
    query: dict[str, Any],
    case: dict[str, Any],
    reference_points: list[dict[str, Any]],
    evidence_images: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """按证据主题筛选参考经验与图片，避免仅凭同页或同 chunk 产生伪关联。"""
    key_references = []
    for point in reference_points:
        text = str(point.get("text") or "").strip()
        if not text:
            continue
        chunk_ids = [str(value) for value in point.get("evidence_chunk_ids") or [] if str(value)]
        if not chunk_ids:
            continue
        key_references.append({
            "text": text[:300],
            "evidence_chunk_ids": chunk_ids[:3],
            "source": "llm",
        })
    # 主题过滤：参考经验必须与当前查询主题可解释交集一致。
    query_topics = _query_topics(query)
    filtered = []
    for item in key_references:
        text = str(item.get("text") or "")
        topic_match = any(term in text for term in query_topics) or not query_topics
        if topic_match:
            filtered.append(item)
    key_references = filtered[:4]

    primary_images, supplemental_images = [], []
    case_topics = _query_topics(query)
    for image in evidence_images:
        caption = str(image.get("caption") or "")
        if not caption:
            continue
        if not _caption_within_case_range(case, caption):
            continue
        if any(term in caption for term in case_topics) or not case_topics:
            if len(primary_images) < MAX_PRIMARY_EVIDENCE_IMAGES:
                primary_images.append(image)
            elif len(supplemental_images) < MAX_SUPPLEMENTAL_IMAGES:
                supplemental_images.append(image)
        elif len(supplemental_images) < MAX_SUPPLEMENTAL_IMAGES:
            supplemental_images.append(image)
    return key_references, primary_images, supplemental_images


def _query_topics(query: dict[str, Any]) -> set[str]:
    """把查询灾种映射为证据主题集合。"""
    topics = set()
    for disaster in query.get("disaster_types") or []:
        for topic, terms in EVIDENCE_TOPIC_TERMS.items():
            if any(term in str(disaster) for term in terms) or str(disaster) in terms:
                topics.add(topic)
    # 灾种为空时不做主题过滤，避免误伤。
    return topics


def _caption_within_case_range(case: dict[str, Any], caption: str) -> bool:
    """判断图注日期是否落在该个例的过程日期范围内（防跨过程图件串用）。"""
    case_range = re.search(
        r"(?:20\d{2}\s*年\s*)?(?P<start_month>\d{1,2})\s*月\s*(?P<start_day>\d{1,2})\s*(?:日|号)?"
        r"\s*[-~～至到]\s*(?:20\d{2}\s*年\s*)?(?:(?P<end_month>\d{1,2})\s*月\s*)?(?P<end_day>\d{1,2})\s*(?:日|号)?",
        str(case.get("date_range") or ""),
    )
    if not case_range:
        return True
    start_month = int(case_range.group("start_month"))
    start_day = int(case_range.group("start_day"))
    end_month = int(case_range.group("end_month") or start_month)
    end_day = int(case_range.group("end_day"))
    crosses_year = (end_month, end_day) < (start_month, start_day)
    caption_dates = []
    current_month = start_month
    for match in re.finditer(
        r"(?:(?:20\d{2})\s*年\s*)?(?:(?P<month>\d{1,2})\s*月\s*)?"
        r"(?P<day>\d{1,2})\s*(?:日|号)",
        str(caption or ""),
    ):
        if match.group("month"):
            current_month = int(match.group("month"))
        day = int(match.group("day"))
        if 1 <= current_month <= 12 and 1 <= day <= 31:
            caption_dates.append((current_month, day))
    if not caption_dates:
        return True
    for month, day in caption_dates:
        if not crosses_year:
            if (start_month, start_day) <= (month, day) <= (end_month, end_day):
                return True
            continue
        if (month, day) >= (start_month, start_day) or (month, day) <= (end_month, end_day):
            return True
    return False
