"""Supervisor 响应裁剪、SSE 载荷与计数转换辅助函数。"""

from __future__ import annotations

import re
from typing import Any

from app.services.query.models import CountEvidence, CountGroup


def _compact_stream_payload(response: dict[str, Any]) -> dict[str, Any]:
    """生成 SSE retrieval 展示载荷：裁剪空数组、空字段与 chunk 原文。

    参数说明：
        response: answer() 的完整响应字典。
    返回：
        仅含前端展示所需字段的字典；cases 的指标空字段与空数组被裁剪，
        chunks 不携带全文，避免把服务端完整响应原样透传。
    """
    payload: dict[str, Any] = {
        "question": response.get("question"),
        "session_id": response.get("session_id"),
        "route": response.get("route"),
        "llm_used": response.get("llm_used"),
        "llm_status": response.get("llm_status"),
        "filters": response.get("filters"),
        "slots": response.get("slots"),
        "citations": response.get("citations") or [],
        "web_search": response.get("web_search"),
        "termination_reason": response.get("termination_reason"),
        "partial": bool(response.get("partial")),
        "budget": response.get("budget"),
        # P3：本轮消息编号（done 前可先落地，前端尽早启用消息操作）。
        "message_id": response.get("assistant_message_id"),
        "version_group_id": response.get("version_group_id") or "",
        "version": int(response.get("version") or 1),
        "regenerated_from_message_id": response.get("regenerated_from_message_id"),
        "regeneration_instruction": response.get("regeneration_instruction") or "",
        "source_user_message_id": response.get("source_user_message_id"),
    }
    for key in ("reference_cases", "warnings", "agent_runs"):
        value = response.get(key)
        if value:
            payload[key] = value
    # 子 Agent 委派回复透传，供前端直接渲染 markdown（可观测性诉求）。
    delegation_replies = response.get("delegation_replies")
    if delegation_replies:
        payload["delegation_replies"] = delegation_replies
    # 相似个例匹配结果透传（top3 + 预报提示），供前端展示。
    matched_cases = response.get("matched_cases")
    if matched_cases:
        payload["matched_cases"] = matched_cases
    forecast_summary = response.get("forecast_summary")
    if forecast_summary:
        payload["forecast_summary"] = forecast_summary
    forecast_tips = response.get("forecast_tips")
    if forecast_tips:
        payload["forecast_tips"] = forecast_tips
    cases = response.get("cases")
    if cases:
        payload["cases"] = [_compact_case(item) for item in cases]
    images = response.get("images")
    if images:
        payload["images"] = [_compact_image(item) for item in images]
    chunks = response.get("chunks")
    if chunks:
        payload["chunks"] = [_compact_chunk(item) for item in chunks]
    return payload


def _compact_done_payload(response: dict[str, Any]) -> dict[str, Any]:
    """生成 SSE done 收尾载荷：只带状态与最终引用，不重复 cases/images/chunks。

    参数说明：
        response: answer() 的完整响应字典。
    返回：
        收尾事件所需的最小字段集合。
    """
    payload: dict[str, Any] = {
        "question": response.get("question"),
        "session_id": response.get("session_id"),
        "route": response.get("route"),
        "llm_used": response.get("llm_used"),
        "llm_status": response.get("llm_status"),
        "slots": response.get("slots"),
        "citations": response.get("citations") or [],
        "web_search": response.get("web_search"),
        "termination_reason": response.get("termination_reason"),
        "partial": bool(response.get("partial")),
        "budget": response.get("budget"),
        # P3：本轮助手消息编号与版本组信息，供前端启用消息操作与版本切换。
        "message_id": response.get("assistant_message_id"),
        "user_message_id": response.get("user_message_id"),
        "version_group_id": response.get("version_group_id") or "",
        "version": int(response.get("version") or 1),
        "regenerated_from_message_id": response.get("regenerated_from_message_id"),
        "regeneration_instruction": response.get("regeneration_instruction") or "",
        "source_user_message_id": response.get("source_user_message_id"),
    }
    for key in ("warnings", "agent_runs", "matched_cases", "forecast_tips"):
        value = response.get(key)
        if value:
            payload[key] = value
    forecast_summary = response.get("forecast_summary")
    if forecast_summary:
        payload["forecast_summary"] = forecast_summary
    return payload


def _case_ref_dict(item: Any) -> dict[str, Any] | None:
    """把个例（dict 或带属性的对象）转成记忆引用最小字段；无效返回 None。

    参数说明：
        item: 响应中的 cases/matched_cases 元素。
    返回：
        含 case_id/title/date_range/disaster_types/… 的引用字典。
    """
    if isinstance(item, dict):
        case_id = str(item.get("case_id") or item.get("id") or "").strip()
        if not case_id:
            return None
        return {
            "case_id": case_id,
            "title": str(item.get("title") or item.get("case_title") or ""),
            "date_range": str(item.get("date_range") or ""),
            "disaster_types": [str(v) for v in (item.get("disaster_types") or [])],
            "affected_areas": [str(v) for v in (item.get("affected_areas") or [])],
            "source_pdf": str(item.get("source_pdf") or ""),
        }
    case_id = str(getattr(item, "case_id", "") or "").strip()
    if not case_id:
        return None
    return {
        "case_id": case_id,
        "title": str(getattr(item, "title", "") or getattr(item, "case_title", "") or ""),
        "date_range": str(getattr(item, "date_range", "") or ""),
        "disaster_types": [str(v) for v in (getattr(item, "disaster_types", None) or [])],
        "affected_areas": [str(v) for v in (getattr(item, "affected_areas", None) or [])],
        "source_pdf": str(getattr(item, "source_pdf", "") or ""),
    }


def _compact_case(case: dict[str, Any]) -> dict[str, Any]:
    """裁剪个例字典：score 为空不输出，指标/预警空字段不输出。

    参数说明：
        case: CaseEvidence.to_dict() 生成的个例字典。
    返回：
        去掉空值后的紧凑个例字典。
    """
    compact: dict[str, Any] = {}
    for key, value in case.items():
        if key == "score" and value is None:
            continue
        if key == "metrics" and isinstance(value, list):
            compact[key] = [_compact_metric(item) for item in value]
        elif key == "warnings" and isinstance(value, list):
            if value:
                compact[key] = value
        elif value is not None:
            compact[key] = value
    return compact


def _compact_metric(metric: dict[str, Any]) -> dict[str, Any]:
    """裁剪指标字典：值为空（None/空串）的辅助字段不输出。

    参数说明：
        metric: MetricEvidence.to_dict() 生成的指标字典。
    返回：
        只保留非空字段的指标字典。
    """
    return {
        key: value
        for key, value in metric.items()
        if value is not None and value != ""
    }


def _compact_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """裁剪文本证据：SSE 展示不携带全文，仅保留定位信息。

    参数说明：
        chunk: ChunkEvidence.to_dict() 生成的文本证据字典。
    返回：
        去掉 text 全文后的紧凑字典（title/score/seq 等定位字段保留）。
    """
    return {
        key: value
        for key, value in chunk.items()
        if key != "text" and value is not None
    }


def _compact_image(image: dict[str, Any]) -> dict[str, Any]:
    """裁剪图件字典：空字段不输出（url 等关键字段保留）。

    参数说明：
        image: ImageEvidence.to_dict() 生成的图件字典。
    返回：
        去掉空值后的紧凑图件字典。
    """
    return {
        key: value
        for key, value in image.items()
        if value is not None and value != ""
    }


def _split_answer_sentences(text: str) -> list[str]:
    """把回答文本按中文句读切分为流式增量。

    参数说明：
        text: 模型回答全文。
    返回：
        按句号/问号/感叹号/换行切分的片段列表（分隔符保留在前段）。
    """
    if not text:
        return []
    tokens = re.split(r"([。！？\n])", text)
    parts: list[str] = []
    buffer = ""
    for token in tokens:
        buffer += token
        if token in "。！？\n" and buffer.strip():
            parts.append(buffer)
            buffer = ""
    if buffer.strip():
        parts.append(buffer)
    return parts

def _counts_from_dict(data: dict[str, Any]) -> CountEvidence:
    """把 PG 子 Agent 返回的 counts 字典转换为冻结证据模型。

    参数说明：
        data: {"total", "case_ids", "groups": [{"key","count","dimension"}]}。
    返回：
        CountEvidence；total 非法时按 0 处理。
    """
    groups = [
        CountGroup(
            key=str(item.get("key") or ""),
            count=int(item.get("count") or 0),
            dimension=str(item.get("dimension") or ""),
        )
        for item in (data.get("groups") or [])
    ]
    return CountEvidence(
        total=int(data.get("total") or 0),
        case_ids=[str(item) for item in (data.get("case_ids") or []) if item],
        groups=groups,
    )
