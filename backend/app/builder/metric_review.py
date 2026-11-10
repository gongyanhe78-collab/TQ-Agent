"""指标语义边界人工复核清单生成。"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from app.core.config import Settings
from app.domain.models import CaseMetricValue, ParsedCase


def review_reason(
    metric: CaseMetricValue,
    case_metrics: list[CaseMetricValue],
) -> str | None:
    """判断指标是否需要人工复核，并返回原因。"""
    text = metric.source_text or ""
    if (
        metric.metric_code == "precipitation_total_max"
        and sum(
            item.metric_code == "precipitation_total_max"
            for item in case_metrics
        )
        > 1
    ):
        return "同一过程存在多个最大值，需确认统计范围"
    if (
        metric.metric_code
        in {"wind_speed_ge_threshold_count", "wind_county_ge_5"}
        and metric.threshold is None
    ):
        return "缺少明确风力阈值"
    if metric.metric_code == "wind_gust_max_scale" and metric.scale:
        if any(separator in metric.scale for separator in ("-", "～", "~", "至")):
            return "等级区间需确认"
    if (
        metric.metric_code in {"wind_gust_max_speed", "wind_max_speed"}
        and "最大" in text
        and "m/s" in text
        and "极大" not in text
        and "阵风" not in text
        and "值出现在" not in text
    ):
        return "最大风速/极大风速语义边界"
    if (
        metric.metric_code == "temp_drop_24h_max"
        and not any(
            keyword in text for keyword in ("24h", "24 小时", "较前一日", "前一日")
        )
    ):
        return "24h/过程降温语义边界"
    if (
        metric.metric_code == "precipitation_avg"
        and any(keyword in text for keyword in ("超过", "以上"))
    ):
        return "平均降水量阈值语义需确认"
    return None


def generate_metric_reviews(settings: Settings, parsed_case: ParsedCase) -> int:
    """为一个已入库个例生成 pending 状态的复核记录。"""
    case_id = parsed_case.case.case_id
    if not case_id:
        return 0
    reviews = [
        (metric, reason)
        for metric in parsed_case.metrics
        if (reason := review_reason(metric, parsed_case.metrics))
    ]
    with psycopg.connect(settings.postgres_dsn) as connection:
        connection.execute(
            "DELETE FROM metric_review WHERE case_id = %s AND status = 'pending'",
            (case_id,),
        )
        for metric, reason in reviews:
            connection.execute(
                """
                INSERT INTO metric_review
                    (review_id, case_id, metric_code, extracted, status, comment)
                VALUES (%s, %s, %s, %s, 'pending', %s)
                """,
                (
                    str(uuid.uuid4()),
                    case_id,
                    metric.metric_code,
                    Jsonb(_metric_payload(metric)),
                    reason,
                ),
            )
    return len(reviews)


def _metric_payload(metric: CaseMetricValue) -> dict:
    """把指标对象转成可写入 JSONB 的结构。"""
    payload = asdict(metric)
    for key, value in payload.items():
        if isinstance(value, date):
            payload[key] = value.isoformat()
    return payload
