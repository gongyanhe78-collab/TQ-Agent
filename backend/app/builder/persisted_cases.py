"""从 PostgreSQL 还原 ParsedCase，供已有数据增量补建向量/复核使用。"""

from __future__ import annotations

from decimal import Decimal

import psycopg

from app.core.config import Settings
from app.domain.models import (
    CaseDisaster,
    CaseMetricValue,
    CaseRecord,
    CaseRegion,
    ParsedCase,
    TextChunk,
)


def load_persisted_cases(
    settings: Settings,
    source_pdf: str | None = None,
) -> list[ParsedCase]:
    """从数据库加载已有个例及其灾种、区域、指标。

    参数说明：
        settings: 项目配置。
        source_pdf: 可选，只加载指定 PDF。
    """
    where = "WHERE source_pdf = %s" if source_pdf else ""
    params = (source_pdf,) if source_pdf else ()
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            f"""
            SELECT case_id::text, case_code, title, source_pdf, year, months,
                   start_date, end_date, summary, weather_facts, forecast_focus,
                   circulation_desc, intensity_desc, confidence
            FROM case_record {where}
            ORDER BY case_code
            """,
            params,
        ).fetchall()
        cases = [_case_from_row(connection, row) for row in rows]
    return cases


def _case_from_row(connection, row) -> ParsedCase:
    """由 case_record 一行加载关联数据。"""
    case = CaseRecord(
        case_id=row[0],
        case_code=row[1],
        title=row[2],
        source_pdf=row[3],
        year=row[4],
        months=list(row[5] or []),
        start_date=row[6],
        end_date=row[7],
        summary=row[8] or "",
        weather_facts=row[9] or "",
        forecast_focus=row[10] or "",
        circulation_desc=row[11] or "",
        intensity_desc=row[12] or "",
        confidence=float(row[13] or 0),
    )
    disasters = [
        CaseDisaster(
            disaster_name=item[0],
            case_id=case.case_id,
            is_primary=bool(item[1]),
            source_text=item[2] or "",
        )
        for item in connection.execute(
            """
            SELECT d.name, cd.is_primary, cd.source_text
            FROM case_disaster cd
            JOIN disaster_type d ON d.disaster_id = cd.disaster_id
            WHERE cd.case_id = %s ORDER BY cd.is_primary DESC, d.name
            """,
            (case.case_id,),
        ).fetchall()
    ]
    regions = [
        CaseRegion(
            region_name=item[0],
            case_id=case.case_id,
            scope=item[1],
            source_text=item[2] or "",
        )
        for item in connection.execute(
            """
            SELECT r.name, cr.scope, cr.source_text
            FROM case_region cr JOIN region r ON r.region_id = cr.region_id
            WHERE cr.case_id = %s ORDER BY r.name
            """,
            (case.case_id,),
        ).fetchall()
    ]
    metrics = [
        CaseMetricValue(
            metric_code=item[0],
            value=_float(item[1]),
            min_value=_float(item[2]),
            max_value=_float(item[3]),
            scale=item[4],
            threshold=_float(item[5]),
            stat_count=item[6],
            location=item[7],
            occurred_on=item[8],
            stat_scope=item[9],
            source_text=item[10] or "",
        )
        for item in connection.execute(
            """
            SELECT md.code, v.value, v.min_value, v.max_value, v.scale,
                   v.threshold, v.stat_count, v.location, v.occurred_on,
                   v.stat_scope, v.source_text
            FROM case_metric_value v
            JOIN metric_definition md ON md.metric_id = v.metric_id
            WHERE v.case_id = %s ORDER BY v.id
            """,
            (case.case_id,),
        ).fetchall()
    ]
    chunks = [
        TextChunk(
            chunk_type=item[0],
            content=item[1],
            title=item[2],
            seq=item[3],
            case_id=case.case_id,
            case_code=case.case_code,
            chunk_id=item[4],
            char_count=item[5],
        )
        for item in connection.execute(
            """
            SELECT chunk_type, content, title, seq, chunk_id::text, char_count
            FROM text_chunk WHERE case_id = %s ORDER BY chunk_type, seq
            """,
            (case.case_id,),
        ).fetchall()
    ]
    return ParsedCase(
        case=case,
        disasters=disasters,
        regions=regions,
        metrics=metrics,
        chunks=chunks,
    )


def _float(value: Decimal | float | int | None) -> float | None:
    """把数据库 Decimal 转为 float。"""
    return float(value) if value is not None else None
