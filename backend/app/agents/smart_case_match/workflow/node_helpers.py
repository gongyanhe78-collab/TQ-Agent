"""相似个例匹配节点的状态记录、摘要与完整性校验辅助函数。"""

from __future__ import annotations

from time import perf_counter
from typing import Any

from app.core.langfuse import child_trace_scope, update_observation


def _score_notes(case: dict[str, Any]) -> list[str]:
    """生成面向业务人员的分数说明，解释各分项来源。"""
    notes = []
    breakdown = case.get("score_breakdown") or {}
    if "disaster" in breakdown:
        notes.append(f"灾种匹配 {breakdown.get('disaster')}")
    if "area" in breakdown:
        notes.append(f"落区匹配 {breakdown.get('area')}")
    if "temporal" in breakdown:
        notes.append(f"季节/时段匹配 {breakdown.get('temporal')}")
    if case.get("semantic_rerank_available"):
        notes.append("已应用语义精排微调")
    return notes


def _result_completeness_warnings(
    state: dict[str, Any],
    matched_cases: list[dict[str, Any]],
) -> list[str]:
    """按业务输出契约判断是否真正完整，避免空研判被误标为正常完成。"""
    warnings = []
    if not matched_cases:
        warnings.append("没有找到达到质量门槛的历史个例。")
        return warnings
    if len(matched_cases) < 3:
        warnings.append(f"有效匹配个例仅 {len(matched_cases)} 个，低于业务期望数量。")
    referenced = sum(1 for item in matched_cases if item.get("key_references"))
    if referenced < len(matched_cases):
        warnings.append(f"有 {len(matched_cases) - referenced} 个匹配个例缺少可核验参考经验。")
    summary = state.get("forecast_summary") or {}
    if not all(summary.get(key) for key in ("similarity_assessment", "core_features", "main_risk")):
        warnings.append("核心结论摘要字段不完整。")
    valid_tips = [
        item for item in state.get("forecast_tips") or []
        if item.get("support_case_ids") and item.get("evidence_chunk_ids") and item.get("text")
    ]
    if len(valid_tips) < 3:
        warnings.append(f"仅生成 {len(valid_tips)} 条证据完整的综合预报提示，低于业务要求的 3 条。")
    return warnings


def _node_ok(state: dict[str, Any], node: str, started: float, **details: Any) -> dict[str, Any]:
    """记录节点状态快照，并通过 Langfuse observation 落盘。"""
    snapshot = dict(state.get("node_status") or {})
    entry = {
        "status": "ok",
        "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        "details": details,
    }
    snapshot[node] = entry
    with child_trace_scope(
        name=f"smart_case_match.node.{node}",
        as_type="span",
        input={"node": node, **details},
    ) as obs:
        update_observation(obs, output=entry, metadata={"node": node})
    return snapshot


def _query_summary(query: dict[str, Any]) -> dict[str, Any]:
    """返回页面确认用的查询摘要，隐藏内部拼接提示文本。"""
    return {
        "process_name": query.get("process_name"),
        "start_date": query.get("start_date"),
        "end_date": query.get("end_date"),
        "date_text": query.get("date_text"),
        "disaster_types": query.get("disaster_types"),
        "affected_areas": query.get("affected_areas"),
        "observation_description": query.get("observation_description"),
        "circulation_description": query.get("circulation_description"),
        "requested_count": query.get("top_n"),
    }
