"""预警区域（warning_region）PostgreSQL 写入仓库（幂等全量重建）。

功能：
    1. rebuild_warning_regions：清空并重算全部预警的区域解析结果；
    2. 区域解析复用 domain.region_parse.parse_warning_cities；
    3. scope 取值：whole=全省覆盖（area_text 含全省别名）/ partial=点名；
    4. region_id 映射一次性加载，避免循环内反复查询。
"""

from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.core.config import Settings
from app.domain.region_parse import parse_warning_cities


def rebuild_warning_regions(settings: Settings) -> dict[str, Any]:
    """全量重建 warning_region：清空旧数据后按预警区域解析结果重写。

    参数说明：
        settings: 项目配置。
    返回：
        {total_warnings, linked_pairs, skipped}，skipped 为未解析出任何市的预警数。
    """
    with psycopg.connect(
        settings.postgres_dsn, row_factory=dict_row
    ) as connection:
        warnings = connection.execute(
            "SELECT warning_id::text AS warning_id, area_text FROM warning"
        ).fetchall()
        city_regions = connection.execute(
            "SELECT region_id, name FROM region WHERE region_type = 'city'"
        ).fetchall()
    region_id_by_name = {str(row["name"]): int(row["region_id"]) for row in city_regions}

    pairs: list[tuple[str, int, str, str]] = []
    linked_warning_ids: set[str] = set()
    for warning in warnings:
        area_text = str(warning["area_text"] or "")
        cities = parse_warning_cities(area_text)
        if not cities:
            continue
        scope = "whole" if _is_whole_scope(area_text) else "partial"
        warning_id = str(warning["warning_id"])
        for city in cities:
            region_id = region_id_by_name.get(city)
            if region_id is None:
                continue
            pairs.append((warning_id, region_id, scope, area_text[:512]))
            linked_warning_ids.add(warning_id)

    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            cursor.execute("DELETE FROM warning_region")
            cursor.executemany(
                """
                INSERT INTO warning_region
                    (warning_id, region_id, scope, source_text)
                VALUES (%s, %s, %s, %s)
                """,
                pairs,
            )
    return {
        "total_warnings": len(warnings),
        "linked_pairs": len(pairs),
        "skipped": len(warnings) - len(linked_warning_ids),
    }


def _is_whole_scope(area_text: str) -> bool:
    """判断预警区域是否为全省覆盖（scope=whole）。"""
    return any(alias in area_text for alias in ("全省", "山西省", "山西全省"))
