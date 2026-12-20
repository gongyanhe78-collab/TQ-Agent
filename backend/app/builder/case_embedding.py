"""个例级画像文本与向量构建。"""

from __future__ import annotations

from app.core.config import Settings
from app.domain.models import CaseMetricValue, ParsedCase
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.storage.milvus.cases import (
    delete_case_vectors,
    insert_case_vectors,
)


def build_case_profile_text(parsed_case: ParsedCase) -> str:
    """构造个例级画像文本，供相似个例匹配向量化。

    参数说明：
        parsed_case: 单个过程及其灾种、区域、指标。
    返回：
        供 text-embedding-v4 使用的画像文本。
    """
    case = parsed_case.case
    disasters = "、".join(item.disaster_name for item in parsed_case.disasters)
    regions = "、".join(item.region_name for item in parsed_case.regions)
    metrics = "；".join(
        _format_metric(item) for item in parsed_case.metrics[:40]
    )
    parts = [
        f"个例：{case.title}",
        f"灾种：{disasters or '无'}",
        f"区域：{regions or '无'}",
        f"实况：{case.weather_facts or case.summary or ''}",
        f"指标：{metrics or '无'}",
    ]
    return "\n".join(parts)[:4000]


def build_case_embeddings(settings: Settings, cases: list[ParsedCase]) -> dict:
    """为个例生成并写入 case_embedding collection。"""
    valid_cases = [item for item in cases if item.case.case_id]
    if not valid_cases:
        return {"case_vector_count": 0}
    texts = [build_case_profile_text(item) for item in valid_cases]
    vectors = DashScopeEmbeddingClient(settings).embed_texts(texts)
    case_ids = [str(item.case.case_id) for item in valid_cases]
    delete_case_vectors(settings, case_ids)
    count = insert_case_vectors(settings, valid_cases, vectors)
    return {"case_vector_count": count}


def _format_metric(metric: CaseMetricValue) -> str:
    """把指标格式化为画像中的可检索文本。"""
    values: list[str] = []
    if metric.value is not None:
        values.append(str(metric.value))
    if metric.min_value is not None or metric.max_value is not None:
        values.append(f"{metric.min_value}~{metric.max_value}")
    if metric.scale:
        values.append(metric.scale)
    if metric.threshold is not None:
        values.append(f"阈值{metric.threshold}")
    if metric.stat_count is not None:
        values.append(f"{metric.stat_count}站/县")
    value_text = ",".join(values) or "无值"
    location = f"@{metric.location}" if metric.location else ""
    return f"{metric.metric_code}={value_text}{location}"
