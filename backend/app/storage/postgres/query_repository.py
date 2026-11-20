"""PostgreSQL 运行期只读查询：结构化过滤与证据装载。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.core.config import Settings
from app.domain.taxonomy import (
    PROVINCE_ALIASES,
    expand_disaster_family,
    region_names_for_match,
)
from app.services.query.models import QueryFilters

_BASE_SELECT = """
SELECT c.case_id::text AS case_id, c.case_code, c.title,
       c.start_date, c.end_date, c.summary, c.weather_facts,
       c.forecast_focus, c.circulation_desc, c.intensity_desc
FROM case_record c
"""


def find_cases(
    settings: Settings,
    filters: QueryFilters,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """按结构化条件查询个例，并一次性装载灾种、区域、指标与预警。

    参数说明：
        settings: 项目配置。
        filters: 已解析的结构化过滤条件。
        limit: 最大返回个例数。
    返回：
        按时间倒序排列的个例证据字典。
    """
    where_sql, params = build_case_filter_sql(filters)
    sql = (
        f"{_BASE_SELECT} {where_sql} "
        "ORDER BY c.start_date DESC NULLS LAST, c.case_code "
        "LIMIT %s"
    )
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(sql, (*params, max(1, limit))).fetchall()
    case_ids = [str(row["case_id"]) for row in rows]
    return _attach_children(settings, rows, case_ids)


def load_cases_by_ids(settings: Settings, case_ids: list[str]) -> list[dict[str, Any]]:
    """按 Milvus 返回的 case_id 批量装载 PostgreSQL 权威事实。

    参数说明：
        settings: 项目配置。
        case_ids: 已排序的个例标识列表，重复项会被去重。
    返回：
        保持输入顺序的个例证据字典；已删除个例会被忽略。
    """
    ordered_ids = [str(item) for item in dict.fromkeys(case_ids) if item]
    if not ordered_ids:
        return []
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            f"{_BASE_SELECT} WHERE c.case_id::text = ANY(%s)",
            (ordered_ids,),
        ).fetchall()
    rows_by_id = {str(row["case_id"]): row for row in rows}
    ordered_rows = [rows_by_id[item] for item in ordered_ids if item in rows_by_id]
    return _attach_children(settings, ordered_rows, ordered_ids)


def build_case_filter_sql(filters: QueryFilters) -> tuple[str, tuple[Any, ...]]:
    """把 QueryFilters 编译为参数化 WHERE 子句。

    参数说明：
        filters: 灾种、区域、时间与指标过滤条件。
    返回：
        WHERE SQL 与按占位符顺序排列的参数。
    """
    clauses: list[str] = []
    params: list[Any] = []

    disaster_names = _expand_disasters(filters.disasters)
    if disaster_names:
        primary_sql = "AND cd.is_primary = TRUE" if filters.primary_disaster_only else ""
        clauses.append(
            "EXISTS (SELECT 1 FROM case_disaster cd "
            "JOIN disaster_type dt ON dt.disaster_id = cd.disaster_id "
            "WHERE cd.case_id = c.case_id "
            "AND (dt.code = ANY(%s) OR dt.name = ANY(%s)) "
            f"{primary_sql})"
        )
        params.extend([disaster_names, disaster_names])

    region_names = _expand_regions(filters.regions)
    if region_names:
        # 全省查询：全部个例均属山西，区域标签缺失（提取缺口）的个例也应纳入，避免漏计。
        is_province_query = any(name in PROVINCE_ALIASES for name in filters.regions)
        # 整体加括号：防止 OR 分支与后续 AND 条件因 SQL 优先级被错误拆分。
        region_clause = (
            "(EXISTS (SELECT 1 FROM case_region cr "
            "JOIN region r ON r.region_id = cr.region_id "
            "LEFT JOIN region_alias ra ON ra.region_id = r.region_id "
            "WHERE cr.case_id = c.case_id "
            "AND (r.name = ANY(%s) OR ra.alias = ANY(%s)))"
        )
        if is_province_query:
            region_clause += (
                " OR NOT EXISTS (SELECT 1 FROM case_region cr2 "
                "WHERE cr2.case_id = c.case_id)"
            )
        region_clause += ")"
        clauses.append(region_clause)
        params.extend([region_names, region_names])

    if filters.year is not None:
        clauses.append("c.year = %s")
        params.append(filters.year)
    if filters.start_date is not None:
        clauses.append("COALESCE(c.end_date, c.start_date) >= %s")
        params.append(filters.start_date)
    if filters.end_date is not None:
        clauses.append("c.start_date <= %s")
        params.append(filters.end_date)
    if filters.start_month_day is not None and filters.end_month_day is not None:
        clauses.append(
            "((EXTRACT(MONTH FROM c.start_date)::int * 100 + "
            "EXTRACT(DAY FROM c.start_date)::int) <= %s) "
            "AND ((EXTRACT(MONTH FROM COALESCE(c.end_date, c.start_date))::int * 100 + "
            "EXTRACT(DAY FROM COALESCE(c.end_date, c.start_date))::int) >= %s)"
        )
        params.extend([filters.end_month_day, filters.start_month_day])

    for metric in filters.metrics:
        metric_sql = (
            "EXISTS (SELECT 1 FROM case_metric_value cmv "
            "JOIN metric_definition md ON md.metric_id = cmv.metric_id "
            "WHERE cmv.case_id = c.case_id AND md.code = %s"
        )
        metric_params: list[Any] = [metric.code]
        if metric.min_value is not None:
            metric_sql += (
                " AND COALESCE(cmv.max_value, cmv.value, cmv.min_value) >= %s"
            )
            metric_params.append(metric.min_value)
        if metric.max_value is not None:
            metric_sql += (
                " AND COALESCE(cmv.min_value, cmv.value, cmv.max_value) <= %s"
            )
            metric_params.append(metric.max_value)
        clauses.append(metric_sql + ")")
        params.extend(metric_params)

    where_sql = "WHERE " + " AND ".join(clauses) if clauses else ""
    return where_sql, tuple(params)


def _attach_children(
    settings: Settings,
    rows: list[dict[str, Any]],
    case_ids: list[str],
) -> list[dict[str, Any]]:
    """批量装载个例的灾种、区域、指标与预警，避免 N+1 查询。"""
    if not rows:
        return []
    normalized_ids = [str(item) for item in dict.fromkeys(case_ids) if item]
    disasters = _group_case_disasters(settings, normalized_ids)
    regions = _group_case_regions(settings, normalized_ids)
    metrics = _group_case_metrics(settings, normalized_ids)
    warnings = _group_case_warnings(settings, normalized_ids)
    results: list[dict[str, Any]] = []
    for row in rows:
        case_id = str(row["case_id"])
        item = dict(row)
        item["disasters"] = disasters.get(case_id, [])
        item["regions"] = regions.get(case_id, [])
        item["metrics"] = metrics.get(case_id, [])
        item["warnings"] = warnings.get(case_id, [])
        results.append(item)
    return results


def _group_case_disasters(settings: Settings, case_ids: list[str]) -> dict[str, list[dict]]:
    """按个例批量读取灾种名称与主灾种标记。"""
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            "SELECT cd.case_id::text AS case_id, dt.name, cd.is_primary "
            "FROM case_disaster cd JOIN disaster_type dt USING (disaster_id) "
            "WHERE cd.case_id::text = ANY(%s) ORDER BY cd.is_primary DESC, dt.name",
            (case_ids,),
        ).fetchall()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(
            {"name": row["name"], "is_primary": bool(row["is_primary"])}
        )
    return dict(grouped)


def _group_case_regions(settings: Settings, case_ids: list[str]) -> dict[str, list[str]]:
    """按个例批量读取规范区域名称。"""
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            "SELECT cr.case_id::text AS case_id, r.name "
            "FROM case_region cr JOIN region r USING (region_id) "
            "WHERE cr.case_id::text = ANY(%s) ORDER BY r.name",
            (case_ids,),
        ).fetchall()
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(str(row["name"]))
    return dict(grouped)


def _group_case_metrics(settings: Settings, case_ids: list[str]) -> dict[str, list[dict]]:
    """按个例批量读取结构化指标事实。"""
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            "SELECT cmv.case_id::text AS case_id, md.code, md.name, md.unit, "
            "cmv.value, cmv.min_value, cmv.max_value, cmv.scale, cmv.threshold, "
            "cmv.stat_count, cmv.location, cmv.occurred_on, cmv.stat_scope, cmv.source_text "
            "FROM case_metric_value cmv JOIN metric_definition md USING (metric_id) "
            "WHERE cmv.case_id::text = ANY(%s) ORDER BY md.category, md.code, cmv.id",
            (case_ids,),
        ).fetchall()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(dict(row))
    return dict(grouped)


def _group_case_warnings(settings: Settings, case_ids: list[str]) -> dict[str, list[dict]]:
    """按个例批量读取关联预警。"""
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            "SELECT cw.case_id::text AS case_id, w.warning_id::text AS warning_id, "
            "w.issue_time, w.warning_type, w.level, w.area_text, w.content, "
            "cw.relation, cw.phase, cw.confidence "
            "FROM case_warning cw JOIN warning w USING (warning_id) "
            "WHERE cw.case_id::text = ANY(%s) ORDER BY w.issue_time",
            (case_ids,),
        ).fetchall()
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(dict(row))
    return dict(grouped)


def _expand_disasters(names: tuple[str, ...]) -> list[str]:
    """展开灾种家族并稳定去重。"""
    expanded = [member for name in names for member in expand_disaster_family(name)]
    return list(dict.fromkeys(expanded))


def _expand_regions(names: tuple[str, ...]) -> list[str]:
    """展开区域别名、成员城市与规范区域名称。"""
    expanded = [member for name in names for member in region_names_for_match(name)]
    return list(dict.fromkeys(expanded))


def count_cases(
    settings: Settings,
    filters: QueryFilters,
    group_by: tuple[str, ...] = (),
    limit: int = 100,
) -> dict[str, Any]:
    """按结构化条件统计个例数量，并按受约束维度分组。

    参数说明：
        settings: 项目配置。
        filters: 已解析的结构化过滤条件（复用 build_case_filter_sql 的 WHERE）。
        group_by: 分组维度，可选 disaster/month/region/year。
        limit: 最多返回的分组数。
    返回：
        {"total": 总个例数, "groups": [{"key", "count", "dimension"}...],
         "case_ids": 命中的个例标识列表}。
    """
    where_sql, params = build_case_filter_sql(filters)
    total_sql = (
        f"SELECT count(DISTINCT c.case_id) AS total "
        f"FROM case_record c {where_sql}"
    )
    ids_sql = (
        f"SELECT c.case_id::text AS case_id FROM case_record c {where_sql} "
        "ORDER BY c.start_date DESC NULLS LAST, c.case_code "
        "LIMIT %s"
    )
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        total = int(connection.execute(total_sql, params).fetchone()["total"])
        rows = connection.execute(ids_sql, (*params, max(1, limit))).fetchall()
    case_ids = [str(row["case_id"]) for row in rows]
    groups: list[dict[str, Any]] = []
    for dimension in group_by:
        groups.extend(_count_groups(settings, filters, dimension, limit))
    result: dict[str, Any] = {"total": total, "groups": groups, "case_ids": case_ids}
    # 方案 D：查询完备性兜底。当按灾种过滤计数时，额外统计“同一时间窗
    # （保留区域/时间条件，去掉灾种过滤）”的全量 total 与个例清单，供
    # 主 Agent / 校验侧对照，识别“漏灾种导致的漏计”（如 7 月漏高温）。
    if filters.disasters:
        result.update(_count_window_stats(settings, filters, limit))
    return result


def _count_window_stats(
    settings: Settings,
    filters: QueryFilters,
    limit: int,
) -> dict[str, Any]:
    """统计同一时间窗（保留区域/时间条件，去掉灾种过滤）的全量个例。

    参数说明：
        settings: 项目配置。
        filters: 原始过滤条件（含灾种/区域/时间）。
        limit: 全量 case_ids 的最大返回数。
    返回：
        {
            "window_total": 去掉灾种过滤后的总数（如 7 月全部灾种=6），
            "window_case_ids": 去掉灾种过滤后的全量个例清单，
            "suggested_missing_disasters": 时间窗内存在、但未包含在
                请求灾种中的灾种列表（如 ["高温"]）。
        }
    """
    window_filters = QueryFilters(
        disasters=(),
        regions=filters.regions,
        year=filters.year,
        start_date=filters.start_date,
        end_date=filters.end_date,
        start_month_day=filters.start_month_day,
        end_month_day=filters.end_month_day,
        primary_disaster_only=False,
        metrics=filters.metrics,
    )
    where_sql, params = build_case_filter_sql(window_filters)
    total_sql = (
        f"SELECT count(DISTINCT c.case_id) AS total "
        f"FROM case_record c {where_sql}"
    )
    ids_sql = (
        f"SELECT c.case_id::text AS case_id FROM case_record c {where_sql} "
        "ORDER BY c.start_date DESC NULLS LAST, c.case_code "
        "LIMIT %s"
    )
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        window_total = int(
            connection.execute(total_sql, params).fetchone()["total"]
        )
        rows = connection.execute(ids_sql, (*params, max(1, limit))).fetchall()
    window_case_ids = [str(row["case_id"]) for row in rows]
    result: dict[str, Any] = {
        "window_total": window_total,
        "window_case_ids": window_case_ids,
    }
    # 时间窗内实际存在的灾种 - 请求灾种展开后的集合 = 可能漏掉的灾种。
    expanded = set(_expand_disasters(tuple(filters.disasters)))
    groups = _count_groups(settings, window_filters, "disaster", limit)
    present = {str(item["key"]) for item in groups}
    missing = sorted(present - expanded)
    result["suggested_missing_disasters"] = missing
    return result


def _count_groups(
    settings: Settings,
    filters: QueryFilters,
    dimension: str,
    limit: int,
) -> list[dict[str, Any]]:
    """按单个受约束维度分组计数（GROUP BY 由代码编译，不接受任意表达式）。

    参数说明：
        settings: 项目配置。
        filters: 结构化过滤条件。
        dimension: disaster/month/region/year 之一。
        limit: 最多返回的分组数。
    返回：
        [{"key": 分组名, "count": 数量, "dimension": 维度}]；未知维度返回空列表。
    """
    joins = ""
    group_expr = ""
    if dimension == "disaster":
        joins = (
            " JOIN case_disaster cd ON cd.case_id = c.case_id "
            "JOIN disaster_type dt ON dt.disaster_id = cd.disaster_id"
        )
        group_expr = "dt.name"
    elif dimension == "month":
        group_expr = "EXTRACT(MONTH FROM c.start_date)::int"
    elif dimension == "region":
        joins = (
            " JOIN case_region cr ON cr.case_id = c.case_id "
            "JOIN region r ON r.region_id = cr.region_id"
        )
        group_expr = "r.name"
    elif dimension == "year":
        group_expr = "c.year"
    else:
        return []
    where_sql, params = build_case_filter_sql(filters)
    sql = (
        f"SELECT {group_expr} AS group_key, count(DISTINCT c.case_id) AS cnt "
        f"FROM case_record c {joins} {where_sql} "
        f"GROUP BY {group_expr} ORDER BY cnt DESC, group_key LIMIT %s"
    )
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(sql, (*params, max(1, limit))).fetchall()
    return [
        {"key": str(row["group_key"]), "count": int(row["cnt"]), "dimension": dimension}
        for row in rows
    ]
