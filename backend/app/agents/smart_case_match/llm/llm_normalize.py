"""相似个例 LLM 输出的归一化与协议清洗辅助函数。"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from ..matching.dimension_profiles import resolve_dimension_profile
from .text_quality import make_transferable_reference, normalize_business_text


def _resolve_case_reference_profile(query: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """只保留查询与单个历史个例共同涉及的灾种配置，降低复合指标对逐例输出的干扰。"""
    query_types = [str(value) for value in query.get("disaster_types") or [] if str(value)]
    case_types = [str(value) for value in case.get("disaster_types") or [] if str(value)]
    merged_types = list(dict.fromkeys([*query_types, *case_types]))
    merged_query = {**query, "disaster_types": merged_types}
    return resolve_dimension_profile(merged_query)


def _normalize_case_reference_output(value: Any) -> dict[str, Any]:
    """兼容模型常见的空值、包装层和字段别名，统一成协议结构。"""
    if not isinstance(value, dict):
        return {}
    known_fields = {"match_reasons", "reference_points", "similarities", "differences", "warning_references"}
    if not (known_fields & set(value)):
        for wrapper in ("result", "data", "case_reference", "reference"):
            nested = value.get(wrapper)
            if isinstance(nested, dict):
                value = nested
                break

    def normalize_text_list(raw: Any, aliases: tuple[str, ...]) -> list[str]:
        if raw is None:
            return []
        items = raw if isinstance(raw, list) else [raw]
        result = []
        for item in items:
            if isinstance(item, str) and item.strip():
                result.append(item.strip())
                continue
            if not isinstance(item, dict):
                continue
            text = next(
                (str(item.get(key) or "").strip() for key in aliases if str(item.get(key) or "").strip()),
                "",
            )
            if text:
                result.append(text)
        return result

    raw_points = value.get("reference_points")
    point_items = raw_points if isinstance(raw_points, list) else ([raw_points] if raw_points is not None else [])
    points = []
    for item in point_items:
        if isinstance(item, str):
            text, evidence = item.strip(), []
        elif isinstance(item, dict):
            text = next((
                str(item.get(key) or "").strip()
                for key in ("text", "reference", "experience", "content")
                if str(item.get(key) or "").strip()
            ), "")
            raw_evidence = next((
                item.get(key) for key in ("evidence_chunk_ids", "chunk_ids", "evidence_ids")
                if item.get(key) is not None
            ), [])
            if isinstance(raw_evidence, str):
                evidence = [part for part in re.split(r"[\s,，、]+", raw_evidence) if part]
            elif isinstance(raw_evidence, list):
                evidence = [str(part).strip() for part in raw_evidence if str(part).strip()]
            else:
                evidence = []
        else:
            continue
        if text:
            points.append({"text": text, "evidence_chunk_ids": evidence})
    return {
        "match_reasons": normalize_text_list(value.get("match_reasons"), ("text", "reason", "content")),
        "reference_points": points,
        "similarities": normalize_text_list(value.get("similarities"), ("text", "similarity", "content")),
        "differences": normalize_text_list(value.get("differences"), ("text", "difference", "content")),
        "warning_references": normalize_text_list(value.get("warning_references"), ("text", "warning", "content")),
    }

def _validated_reference_points(data: dict[str, Any], allowed_chunks: set[str]) -> list[dict[str, Any]]:
    """逐条保留文本和证据ID都有效的参考经验，单条异常不再使整份模型输出作废。"""
    points = []
    for item in data.get("reference_points") or []:
        if not isinstance(item, dict) or not str(item.get("text") or "").strip():
            continue
        evidence = [
            str(value) for value in item.get("evidence_chunk_ids") or []
            if str(value) in allowed_chunks
        ]
        text = make_transferable_reference(item.get("text"), 90)
        if evidence and text:
            points.append({"text": text, "evidence_chunk_ids": list(dict.fromkeys(evidence))[:3]})
    return points[:4]


def _string_list(value: Any, limit: int, text_limit: int) -> list[str]:
    """把任意值转为限长字符串列表。"""
    items = value if isinstance(value, list) else ([value] if value is not None else [])
    result = []
    for item in items:
        text = normalize_business_text(item, text_limit)
        if text:
            result.append(text)
        if len(result) >= limit:
            break
    return result


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    """从纯 JSON 或 Markdown 代码块中提取第一个对象。"""
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def _validation_error_summary(exc: ValidationError) -> list[dict[str, str]]:
    """记录校验字段路径与错误类型，不把模型正文或用户材料复制到后台日志。"""
    return [
        {
            "loc": ".".join(str(part) for part in error.get("loc") or []),
            "type": str(error.get("type") or ""),
            "msg": str(error.get("msg") or ""),
        }
        for error in exc.errors(include_url=False, include_context=False, include_input=False)[:12]
    ]


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """递归清理 JSON Schema 中 OpenAI 端点不认识的 key（如 title）。"""
    if isinstance(schema, dict):
        result: dict[str, Any] = {}
        for key, value in schema.items():
            if key in {"title", "default"}:
                continue
            result[key] = _clean_json_schema(value)
        return result
    if isinstance(schema, list):
        return [_clean_json_schema(item) for item in schema]
    return schema
