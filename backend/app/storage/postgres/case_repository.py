"""个例、文本块与指标的 PostgreSQL 写入仓库。"""

from __future__ import annotations

import uuid

import psycopg

from app.core.config import Settings
from app.domain.models import ParsedCase


def find_case_ids_by_source_pdf(settings: Settings, source_pdf: str) -> list[str]:
    """查询某个源 PDF 已存在的 case_id。"""
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            "SELECT case_id::text FROM case_record WHERE source_pdf = %s",
            (source_pdf,),
        ).fetchall()
    return [row[0] for row in rows]


def delete_cases_by_source_pdf(settings: Settings, source_pdf: str) -> int:
    """删除某个源 PDF 的旧个例，关联表由外键级联清理。"""
    with psycopg.connect(settings.postgres_dsn) as connection:
        cursor = connection.execute(
            "DELETE FROM case_record WHERE source_pdf = %s",
            (source_pdf,),
        )
        deleted = cursor.rowcount
    return int(deleted)


def insert_parsed_case(settings: Settings, parsed_case: ParsedCase) -> dict:
    """写入一个个例及其灾种、区域、指标与文本块。

    参数说明：
        settings: 项目配置。
        parsed_case: 领域层解析结果；函数会回填 case_id 与 chunk_id。
    返回：
        写入数量与未匹配字典项，便于 Builder 生成复核信息。
    """
    case = parsed_case.case
    case.case_id = case.case_id or str(uuid.uuid4())
    if not case.case_code:
        raise ValueError(f"个例缺少 case_code：{case.title}")

    unresolved_disasters: list[str] = []
    unresolved_regions: list[str] = []
    unresolved_metrics: list[str] = []
    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            _insert_case_record(cursor, parsed_case)
            for disaster in parsed_case.disasters:
                disaster_id = _lookup_id(
                    cursor, "disaster_type", "disaster_id", "code", disaster.disaster_name
                )
                if disaster_id is None:
                    unresolved_disasters.append(disaster.disaster_name)
                    continue
                cursor.execute(
                    """
                    INSERT INTO case_disaster
                        (case_id, disaster_id, is_primary, source_text)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (case_id, disaster_id) DO UPDATE
                    SET is_primary = EXCLUDED.is_primary,
                        source_text = EXCLUDED.source_text
                    """,
                    (
                        case.case_id,
                        disaster_id,
                        disaster.is_primary,
                        _clip(disaster.source_text, 512),
                    ),
                )
            for region in parsed_case.regions:
                region_id = _lookup_region(cursor, region.region_name)
                if region_id is None:
                    unresolved_regions.append(region.region_name)
                    continue
                cursor.execute(
                    """
                    INSERT INTO case_region (case_id, region_id, scope, source_text)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (case_id, region_id) DO UPDATE
                    SET scope = EXCLUDED.scope,
                        source_text = EXCLUDED.source_text
                    """,
                    (
                        case.case_id,
                        region_id,
                        region.scope,
                        _clip(region.source_text, 512),
                    ),
                )
            for metric in parsed_case.metrics:
                occurred_on = _backfill_year(metric.occurred_on, case.year)
                metric_id = _lookup_id(
                    cursor, "metric_definition", "metric_id", "code", metric.metric_code
                )
                if metric_id is None:
                    unresolved_metrics.append(metric.metric_code)
                    continue
                cursor.execute(
                    """
                    INSERT INTO case_metric_value
                        (case_id, metric_id, value, min_value, max_value, scale,
                         threshold, stat_count, location, occurred_on,
                         stat_scope, source_text)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        case.case_id,
                        metric_id,
                        metric.value,
                        metric.min_value,
                        metric.max_value,
                        _clip(metric.scale, 16),
                        metric.threshold,
                        metric.stat_count,
                        _clip(metric.location, 64),
                        occurred_on,
                        _clip(metric.stat_scope, 32),
                        metric.source_text,
                    ),
                )
            for chunk in parsed_case.chunks:
                chunk.case_id = case.case_id
                chunk.case_code = case.case_code
                chunk.chunk_id = chunk.chunk_id or str(uuid.uuid4())
                cursor.execute(
                    """
                    INSERT INTO text_chunk
                        (chunk_id, case_id, chunk_type, title, seq, content, char_count)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        chunk.chunk_id,
                        case.case_id,
                        chunk.chunk_type,
                        chunk.title,
                        chunk.seq,
                        chunk.content,
                        chunk.char_count or len(chunk.content),
                    ),
                )

    return {
        "case_id": case.case_id,
        "case_code": case.case_code,
        "disasters": len(parsed_case.disasters) - len(unresolved_disasters),
        "regions": len(parsed_case.regions) - len(unresolved_regions),
        "metrics": len(parsed_case.metrics) - len(unresolved_metrics),
        "chunks": len(parsed_case.chunks),
        "unresolved_disasters": unresolved_disasters,
        "unresolved_regions": unresolved_regions,
        "unresolved_metrics": unresolved_metrics,
    }


def _insert_case_record(cursor, parsed_case: ParsedCase) -> None:
    """写入 case_record 主表。"""
    case = parsed_case.case
    cursor.execute(
        """
        INSERT INTO case_record
            (case_id, case_code, title, source_pdf, source_pages, year, months,
             start_date, end_date, summary, weather_facts, forecast_focus,
             circulation_desc, intensity_desc, confidence)
        VALUES (%s, %s, %s, %s, %s, %s, %s::smallint[], %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            case.case_id,
            case.case_code,
            case.title,
            case.source_pdf,
            case.source_pages,
            case.year,
            case.months or [],
            case.start_date,
            case.end_date,
            case.summary,
            case.weather_facts,
            case.forecast_focus,
            case.circulation_desc,
            case.intensity_desc,
            case.confidence,
        ),
    )


def _lookup_id(cursor, table: str, id_column: str, code_column: str, code: str) -> int | None:
    """按 code 查询字典主键；表名来自内部固定常量。"""
    cursor.execute(
        f"SELECT {id_column} FROM {table} WHERE {code_column} = %s",
        (code,),
    )
    row = cursor.fetchone()
    return int(row[0]) if row else None


def _lookup_region(cursor, alias: str) -> int | None:
    """通过区域别名查询规范区域主键。"""
    cursor.execute(
        "SELECT region_id FROM region_alias WHERE alias = %s",
        (alias,),
    )
    row = cursor.fetchone()
    return int(row[0]) if row else None


def _clip(value: str | None, limit: int) -> str | None:
    """截断数据库定长字段，避免超长输入中断整批构建。"""
    return value[:limit] if value else value

def _backfill_year(value, year):
    """把指标日期年份回填为个例年份，避免 LLM 默认年份（如 2023）与个例不一致。

    参数说明：
        value: 指标 occurred_on 日期。
        year: 个例年份（case_record.year）。
    返回：
        回填后的日期；value 为空或年份一致或替换失败时原样返回。
    """
    if value is None or not year:
        return value
    if value.year == year:
        return value
    try:
        return value.replace(year=year)
    except ValueError:
        return value
