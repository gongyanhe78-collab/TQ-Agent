"""综合分析主页 PostgreSQL 只读聚合仓库。

职责：为仪表盘 API 提供聚合读侧，全部为只读查询，直接使用 psycopg 连接
（沿用 settings.postgres_dsn）。涉及区域展开/灾种矩阵等轻量聚合在 Python 侧
完成（数据量小：24 个过程、219 条预警、204 张图件）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.core.config import Settings
from app.domain.models import Warning
from app.domain.region_parse import expand_case_cities
from app.domain.taxonomy import SHANXI_CITIES

# 极值榜单指标配置：metric_code -> (中文名, 单位, 排序方向)
# asc=True 表示取最小值（如最低气温），asc=False 取最大值。
EXTREME_METRICS: dict[str, tuple[str, str, bool]] = {
    "wind_gust_max_speed": ("极大风速", "m/s", False),
    "temp_max": ("最高气温", "℃", False),
    "temp_min": ("最低气温", "℃", True),
    "precipitation_total_max": ("过程最大降水量", "mm", False),
}


def asset_counts(settings: Settings) -> dict[str, int]:
    """数据资产 KPI：各表基础计数。

    参数说明：
        settings: 项目配置。
    返回：
        {processes, warnings, images, metrics, months, cities}。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        row = connection.execute(
            """
            SELECT
              (SELECT count(*) FROM case_record) AS processes,
              (SELECT count(*) FROM warning) AS warnings,
              (SELECT count(*) FROM image_metadata) AS images,
              (SELECT count(*) FROM case_metric_value) AS metrics,
              (SELECT count(DISTINCT to_char(start_date, 'YYYY-MM')) FROM case_record) AS months,
              (SELECT count(*) FROM region WHERE region_type = 'city') AS cities
            """
        ).fetchone()
    return {key: int(row[key]) for key in ("processes", "warnings", "images", "metrics", "months", "cities")}


def city_named_counts(settings: Settings) -> list[dict[str, Any]]:
    """各市被点名过程数（排除全省覆盖）。

    口径：case_region 中"山西/全省"（province 类型）覆盖不计入点名；
    区域别名（晋北等）展开到市后计数；同一过程多次点名按一次计。

    参数说明：
        settings: 项目配置。
    返回：
        [{name, named_count}]，按 named_count 降序。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT cr.case_id::text AS case_id, r.name AS region_name,
                   r.region_type, cr.scope
            FROM case_region cr JOIN region r USING (region_id)
            """
        ).fetchall()
    named_by_case: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["region_type"] == "province":
            continue
        cities = expand_case_cities([str(row["region_name"])])
        named_by_case[str(row["case_id"])].update(cities)
    counts: dict[str, int] = defaultdict(int)
    for cities in named_by_case.values():
        for city in cities:
            counts[city] += 1
    return [
        {"name": city, "named_count": counts.get(city, 0)}
        for city in sorted(SHANXI_CITIES, key=lambda c: (-counts.get(c, 0), c))
    ]


def disaster_city_matrix(settings: Settings) -> dict[str, Any]:
    """灾种×城市交叉统计（排除全省覆盖）。

    口径：与各市受灾热度一致，仅按"点名区域"统计——province 类型
    （山西/全省）覆盖不展开到 11 市；区域别名（晋北等）展开到市后计数；
    某过程没有任何点名区域（如仅标注全省）时不计入矩阵，避免被全省
    覆盖淹没导致各市数值趋同。

    参数说明：
        settings: 项目配置。
    返回：
        {disasters: [灾种名], matrix: {市名: {灾种名: 过程数}}}。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        case_ids = [
            str(r["case_id"])
            for r in connection.execute("SELECT case_id::text AS case_id FROM case_record").fetchall()
        ]
        dis_rows = connection.execute(
            """
            SELECT cd.case_id::text AS case_id, dt.name AS disaster
            FROM case_disaster cd JOIN disaster_type dt USING (disaster_id)
            WHERE cd.case_id::text = ANY(%s)
            """,
            (case_ids,),
        ).fetchall()
        reg_rows = connection.execute(
            """
            SELECT cr.case_id::text AS case_id, r.name AS region_name
            FROM case_region cr JOIN region r USING (region_id)
            WHERE cr.case_id::text = ANY(%s)
              AND r.region_type <> 'province'
            """,
            (case_ids,),
        ).fetchall()
    disasters_by_case: dict[str, set[str]] = defaultdict(set)
    for row in dis_rows:
        disasters_by_case[str(row["case_id"])].add(str(row["disaster"]))
    cities_by_case: dict[str, set[str]] = defaultdict(set)
    for row in reg_rows:
        cities_by_case[str(row["case_id"])].update(
            expand_case_cities([str(row["region_name"])])
        )
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    disaster_names: set[str] = set()
    for case_id, disasters in disasters_by_case.items():
        cities = cities_by_case.get(case_id)
        if not cities:
            # 该过程无点名区域（全省覆盖或未标注），不计入任何市。
            continue
        for disaster in disasters:
            disaster_names.add(disaster)
            for city in cities:
                matrix[city][disaster] += 1
    return {
        "disasters": sorted(disaster_names),
        "matrix": {
            city: dict(matrix[city]) for city in SHANXI_CITIES
        },
    }

def extreme_top(
    settings: Settings,
    metric_code: str,
    limit: int = 5,
) -> dict[str, Any]:
    """极值榜单：按指标取 TOP N（带站点/日期/来源）。

    参数说明：
        settings: 项目配置。
        metric_code: 指标 code（见 EXTREME_METRICS）。
        limit: 返回条数。
    返回：
        {metric, name, unit, items: [{value, location, occurred_on, case_title}]}；
        未知指标返回空 items。
    """
    if metric_code not in EXTREME_METRICS:
        return {"metric": metric_code, "name": metric_code, "unit": "", "items": []}
    name, unit, asc = EXTREME_METRICS[metric_code]
    direction = "ASC" if asc else "DESC"
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            f"""
            SELECT cmv.value, cmv.location, cmv.occurred_on, c.title AS case_title,
                   cmv.source_text
            FROM case_metric_value cmv
            JOIN metric_definition md ON md.metric_id = cmv.metric_id
            JOIN case_record c ON c.case_id = cmv.case_id
            WHERE md.code = %s AND cmv.value IS NOT NULL
            ORDER BY cmv.value {direction} NULLS LAST
            LIMIT %s
            """,
            (metric_code, max(1, limit)),
        ).fetchall()
    items = [
        {
            "value": float(row["value"]),
            "location": row["location"] or "",
            "occurred_on": (
                row["occurred_on"].isoformat() if row["occurred_on"] else ""
            ),
            "case_title": row["case_title"] or "",
        }
        for row in rows
    ]
    return {"metric": metric_code, "name": name, "unit": unit, "items": items}


def warnings_all(settings: Settings) -> list[Warning]:
    """读取全量预警（按发布时间升序）。

    参数说明：
        settings: 项目配置。
    返回：
        Warning 领域模型列表。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT warning_id::text AS warning_id, issue_time, warning_type, level,
                   COALESCE(variant, '') AS variant, area_text, content,
                   source_pdf, month_report, is_attached
            FROM warning ORDER BY issue_time
            """
        ).fetchall()
    return [
        Warning(
            warning_id=str(row["warning_id"]),
            issue_time=row["issue_time"],
            warning_type=str(row["warning_type"]),
            level=str(row["level"]),
            variant=str(row["variant"]) or None,
            area_text=str(row["area_text"] or ""),
            content=str(row["content"] or ""),
            source_pdf=row["source_pdf"],
            month_report=row["month_report"],
            is_attached=bool(row["is_attached"]),
        )
        for row in rows
    ]


def cases_all(settings: Settings) -> list[dict[str, Any]]:
    """读取全量过程（含灾种/区域，按开始日期升序）。

    参数说明：
        settings: 项目配置。
    返回：
        [{case_id, case_code, title, start_date, end_date, disasters, regions}]。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        case_rows = connection.execute(
            "SELECT case_id::text AS case_id, case_code, title, start_date, end_date "
            "FROM case_record ORDER BY start_date"
        ).fetchall()
        case_ids = [str(row["case_id"]) for row in case_rows]
        dis_rows = connection.execute(
            """
            SELECT cd.case_id::text AS case_id, dt.name AS disaster
            FROM case_disaster cd JOIN disaster_type dt USING (disaster_id)
            WHERE cd.case_id::text = ANY(%s)
            """,
            (case_ids,),
        ).fetchall()
        reg_rows = connection.execute(
            """
            SELECT cr.case_id::text AS case_id, r.name AS region_name
            FROM case_region cr JOIN region r USING (region_id)
            WHERE cr.case_id::text = ANY(%s)
            """,
            (case_ids,),
        ).fetchall()
    disasters_by_case: dict[str, list[str]] = defaultdict(list)
    for row in dis_rows:
        disasters_by_case[str(row["case_id"])].append(str(row["disaster"]))
    regions_by_case: dict[str, list[str]] = defaultdict(list)
    for row in reg_rows:
        regions_by_case[str(row["case_id"])].append(str(row["region_name"]))
    return [
        {
            "case_id": str(row["case_id"]),
            "case_code": row["case_code"] or "",
            "title": row["title"] or "",
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "disasters": disasters_by_case.get(str(row["case_id"]), []),
            "regions": regions_by_case.get(str(row["case_id"]), []),
        }
        for row in case_rows
    ]


def gallery_items(
    settings: Settings,
    month: str | None = None,
    limit: int = 60,
) -> list[dict[str, Any]]:
    """图件画廊：image_metadata 全量（可选月份过滤）。

    参数说明：
        settings: 项目配置。
        month: 月份过滤（YYYY-MM）；None 返回全部。
        limit: 最大返回条数。
    返回：
        [{image_id, image_type, caption, case_id, case_title, minio_bucket,
          minio_object}]。
    """
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT im.image_id::text AS image_id, im.case_id::text AS case_id,
                   im.image_type, im.minio_bucket, im.minio_object,
                   im.caption, c.title AS case_title, c.start_date
            FROM image_metadata im
            LEFT JOIN case_record c ON c.case_id = im.case_id
            WHERE (%s::text IS NULL OR to_char(c.start_date, 'YYYY-MM') = %s)
            ORDER BY im.image_id
            LIMIT %s
            """,
            (month, month, max(1, limit)),
        ).fetchall()
    return [dict(row) for row in rows]
