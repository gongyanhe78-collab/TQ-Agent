"""把存储层查询行转换为稳定的问答证据对象。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.core.config import Settings
from app.services.query.models import (
    CaseEvidence,
    ChunkEvidence,
    ImageEvidence,
    MetricEvidence,
    WarningEvidence,
)


def to_case_evidence(
    rows: list[dict[str, Any]],
    scores: dict[str, float | None],
) -> list[CaseEvidence]:
    """把 PostgreSQL 个例字典转换为稳定证据模型。

    参数说明：
        rows: 已装载灾种、区域、指标与预警的个例字典。
        scores: case_id 到向量相似度的映射。
    """
    cases: list[CaseEvidence] = []
    for row in rows:
        case_id = str(row.get("case_id") or "")
        if not case_id:
            continue
        cases.append(
            CaseEvidence(
                case_id=case_id,
                case_code=str(row.get("case_code") or ""),
                title=str(row.get("title") or ""),
                start_date=row.get("start_date"),
                end_date=row.get("end_date"),
                disasters=tuple(
                    str(item.get("name"))
                    for item in row.get("disasters", [])
                    if item.get("name")
                ),
                regions=tuple(str(item) for item in row.get("regions", []) if item),
                score=scores.get(case_id),
                metrics=tuple(_metric_evidence(item) for item in row.get("metrics", [])),
                warnings=tuple(
                    _warning_evidence(item) for item in row.get("warnings", [])
                ),
            )
        )
    return cases


def load_image_evidence(
    settings: Settings,
    cases: list[CaseEvidence],
    disasters: tuple[str, ...],
    warnings: list[str],
    image_finder: Callable[..., list[dict[str, Any]]],
    url_builder: Callable[..., str],
    max_images: int,
) -> list[ImageEvidence]:
    """读取图件元数据并生成浏览器可访问的短期 URL。

    参数说明：
        settings: 项目配置。
        cases: 已经命中的个例证据。
        disasters: 用户问题中的灾种，用于收紧图件映射。
        warnings: 检索告警列表，函数会就地追加可解释降级信息。
        image_finder: 图件查询函数。
        url_builder: 预签名 URL 生成函数。
        max_images: 最大返回图件数。
    """
    case_ids = [case.case_id for case in cases]
    if not case_ids:
        return []
    try:
        rows = image_finder(settings, case_ids, disasters, max_images)
    except Exception as exc:
        warnings.append(f"图件元数据读取失败：{type(exc).__name__}")
        return []
    images: list[ImageEvidence] = []
    for row in rows:
        try:
            url = url_builder(
                settings,
                str(row["minio_bucket"]),
                str(row["minio_object"]),
            )
        except Exception as exc:
            warnings.append(f"图件预签名失败：{type(exc).__name__}")
            continue
        images.append(
            ImageEvidence(
                image_id=str(row["image_id"]),
                case_id=str(row.get("case_id") or "") or None,
                image_type=str(row.get("image_type") or ""),
                caption=str(row.get("caption") or ""),
                object_bucket=str(row["minio_bucket"]),
                object_key=str(row["minio_object"]),
                disasters=tuple(str(item) for item in row.get("disasters", [])),
                url=url,
            )
        )
    return images


def case_scores(chunks: list[ChunkEvidence]) -> dict[str, float | None]:
    """把块级 RRF 分数聚合为个例展示分，保留逐案最高分。"""
    scores: dict[str, float | None] = {}
    for chunk in chunks:
        current = scores.get(chunk.case_id)
        if current is None or chunk.score > current:
            scores[chunk.case_id] = chunk.score
    return scores


def _metric_evidence(row: dict[str, Any]) -> MetricEvidence:
    """把指标查询行转换为证据模型。"""
    return MetricEvidence(
        code=str(row.get("code") or ""),
        name=str(row.get("name") or ""),
        unit=str(row.get("unit") or ""),
        value=_number(row.get("value")),
        min_value=_number(row.get("min_value")),
        max_value=_number(row.get("max_value")),
        scale=str(row.get("scale") or ""),
        threshold=_number(row.get("threshold")),
        stat_count=int(row["stat_count"]) if row.get("stat_count") is not None else None,
        location=str(row.get("location") or ""),
        occurred_on=row.get("occurred_on"),
        stat_scope=str(row.get("stat_scope") or ""),
        source_text=str(row.get("source_text") or ""),
    )


def _warning_evidence(row: dict[str, Any]) -> WarningEvidence:
    """把预警查询行转换为证据模型。"""
    issue_time = row.get("issue_time")
    return WarningEvidence(
        warning_id=str(row.get("warning_id") or ""),
        issue_time=(
            issue_time.isoformat()
            if hasattr(issue_time, "isoformat")
            else str(issue_time or "")
        ),
        warning_type=str(row.get("warning_type") or ""),
        level=str(row.get("level") or ""),
        area_text=str(row.get("area_text") or ""),
        content=str(row.get("content") or ""),
        relation=str(row.get("relation") or ""),
        phase=str(row.get("phase") or ""),
        confidence=_number(row.get("confidence")),
    )


def _number(value: Any) -> float | None:
    """把 Decimal/字符串安全转换为浮点数。"""
    return float(value) if value is not None else None