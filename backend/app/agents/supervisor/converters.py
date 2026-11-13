"""Supervisor 证据合并与字典转换：子 Agent 证据 → 运行期证据模型。

子 Agent 返回的是检索后的权威事实（PG 为业务事实权威、Milvus 为原文），
同 case_id / chunk_id / image_id 时用新值替换旧值，避免快速路径的
残缺证据覆盖子 Agent 的完整证据。
"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.agents.protocol import ResultMessage
from app.services.query.evidence import to_case_evidence


def merge_cases(
    current: list[Any],
    incoming: list[dict[str, Any]] | None,
) -> list[Any]:
    """按 case_id 合并个例证据（同 case_id 用新值替换）。

    参数说明：
        current: 当前证据包中的个例列表。
        incoming: 子 Agent 返回的 case 字典列表。
    返回：
        合并后的个例证据列表。
    """
    if not incoming:
        return current
    merged: dict[str, Any] = {}
    for case in current:
        merged[str(case.case_id)] = case
    for item in incoming:
        case_id = str(item.get("case_id") or "")
        if case_id:
            merged[case_id] = case_from_dict(item)
    return list(merged.values())


def merge_chunks(
    current: list[Any],
    incoming: list[dict[str, Any]] | None,
) -> list[Any]:
    """按 chunk_id 合并文本块证据（同 chunk_id 用新值替换）。"""
    if not incoming:
        return current
    merged: dict[str, Any] = {}
    for chunk in current:
        merged[str(chunk.chunk_id)] = chunk
    for item in incoming:
        chunk_id = str(item.get("chunk_id") or "")
        if chunk_id:
            merged[chunk_id] = chunk_from_dict(item)
    return list(merged.values())


def merge_images(
    current: list[Any],
    incoming: list[dict[str, Any]] | None,
) -> list[Any]:
    """按 image_id 合并图件证据（同 image_id 用新值替换）。"""
    if not incoming:
        return current
    merged: dict[str, Any] = {}
    for image in current:
        merged[str(image.image_id)] = image
    for item in incoming:
        image_id = str(item.get("image_id") or "")
        if image_id:
            merged[image_id] = image_from_dict(item)
    return list(merged.values())


def _disaster_names(data: dict[str, Any]) -> list[dict[str, Any]]:
    """从 case 字典中提取灾种名称列表，兼容字符串与字典两种形态。

    参数说明：
        data: PG 子 Agent 返回的 case 字典。
    返回：
        [{"name": 灾种名}] 列表；空值被过滤。
    """
    names: list[str] = []
    for item in (data.get("disasters") or []):
        if isinstance(item, dict):
            name = str(item.get("name") or "")
        else:
            name = str(item)
        if name:
            names.append(name)
    return [{"name": name} for name in names]


def _parse_date(value: Any) -> date | None:
    """把 ISO 日期字符串或 date 对象解析为 date。"""
    if value is None:
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def case_from_dict(data: dict[str, Any]) -> Any:
    """把 case 字典转回 CaseEvidence。

    参数说明：
        data: PG 子 Agent 返回的 case 字典。
    """
    rows = [{
        "case_id": data.get("case_id"),
        "case_code": data.get("case_code"),
        "title": data.get("title"),
        "start_date": _parse_date(data.get("start_date")),
        "end_date": _parse_date(data.get("end_date")),
        # disasters 可能来自 to_dict()（字符串列表）或 _attach_children（字典列表），
        # 统一提取 name，避免把 {"name": ...} 字典当字符串导致灾种判定失效。
        "disasters": _disaster_names(data),
        "regions": data.get("regions") or [],
        "metrics": [
            {
                "code": m.get("code"), "name": m.get("name"), "unit": m.get("unit"),
                "value": m.get("value"), "min_value": m.get("min_value"),
                "max_value": m.get("max_value"), "scale": m.get("scale"),
                "threshold": m.get("threshold"), "stat_count": m.get("stat_count"),
                "location": m.get("location"),
                "occurred_on": _parse_date(m.get("occurred_on")),
                "stat_scope": m.get("stat_scope"), "source_text": m.get("source_text"),
            }
            for m in (data.get("metrics") or [])
        ],
        "warnings": [],
    }]
    return to_case_evidence(rows, {})[0]


def chunk_from_dict(data: dict[str, Any]) -> Any:
    """把 chunk 字典转回 ChunkEvidence。"""
    from app.services.query.models import ChunkEvidence
    return ChunkEvidence(
        chunk_id=str(data.get("chunk_id") or ""),
        case_id=str(data.get("case_id") or ""),
        case_code=str(data.get("case_code") or ""),
        chunk_type=str(data.get("chunk_type") or ""),
        title=str(data.get("title") or ""),
        text=str(data.get("text") or ""),
        score=float(data.get("score") or 0.0),
        seq=int(data.get("seq") or 0),
    )


def image_from_dict(data: dict[str, Any]) -> Any:
    """把 image 字典转回 ImageEvidence。"""
    from app.services.query.models import ImageEvidence
    return ImageEvidence(
        image_id=str(data.get("image_id") or ""),
        case_id=data.get("case_id"),
        image_type=str(data.get("image_type") or ""),
        caption=str(data.get("caption") or ""),
        object_bucket=str(data.get("object_bucket") or ""),
        object_key=str(data.get("object_key") or ""),
        disasters=tuple(data.get("disasters") or ()),
        url=str(data.get("url") or ""),
    )


def elapsed_ms(result: ResultMessage) -> int:
    """读取子 Agent 结果耗时。"""
    return result.stats.get("elapsed_ms", 0)
