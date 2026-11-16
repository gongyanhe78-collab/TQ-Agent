"""确定性工具：PostgreSQL 结构化检索（供 PG 子 Agent 调用，不改存储实现）。"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.services.query.models import MetricFilter, QueryFilters
from app.services.query.evidence import to_case_evidence
from app.storage.postgres.query_repository import count_cases, find_cases, load_cases_by_ids
from app.agents.tools.schemas import PgCountParams, PgSearchParams
from app.core.langfuse import traced_tool


@traced_tool("pg_find_cases", count_key="cases")
def pg_find_cases(settings: Settings, params: PgSearchParams) -> dict[str, Any]:
    """按结构化条件检索个例并装载权威事实。

    参数说明：
        settings: 项目配置。
        params: 已通过契约校验的检索参数。
    返回：
        {"cases": [CaseEvidence.to_dict()...]}；未命中时 cases 为空列表。
    """
    filters = QueryFilters(
        disasters=tuple(params.disasters),
        regions=tuple(params.regions),
        year=params.year,
        start_date=params.start_date,
        end_date=params.end_date,
        metrics=tuple(
            MetricFilter(code=code) for code in params.metrics
        ),
    )
    # 跨轮指代场景：传入 case_ids 白名单时忽略其他过滤条件，只按白名单返回，
    # 避免模型按日期窗/灾种全库检索把白名单外个例（如 2.19）带回来。
    if params.case_ids:
        rows = load_cases_by_ids(settings, params.case_ids)
        cases = to_case_evidence(rows, {})
        return {"cases": [case.to_dict() for case in cases], "mode": "whitelist"}
    rows = find_cases(settings, filters, limit=params.limit)
    cases = to_case_evidence(rows, {})
    return {"cases": [case.to_dict() for case in cases]}


@traced_tool("pg_count_cases", count_key="case_ids")
def pg_count_cases(settings: Settings, params: PgCountParams) -> dict[str, Any]:
    """按结构化条件统计个例数量并按受约束维度分组（确定性 COUNT/GROUP BY）。

    参数说明：
        settings: 项目配置。
        params: 已通过契约校验的计数参数（group_by 为受约束枚举）。
    返回：
        {"total": 总次数, "groups": [{"key", "count", "dimension"}...],
         "case_ids": 命中的个例清单}。
    """
    filters = QueryFilters(
        disasters=tuple(params.disasters),
        regions=tuple(params.regions),
        year=params.year,
        start_date=params.start_date,
        end_date=params.end_date,
        metrics=tuple(
            MetricFilter(code=code) for code in params.metrics
        ),
    )
    return count_cases(
        settings,
        filters,
        group_by=tuple(params.group_by),
        limit=params.limit,
    )


@traced_tool("pg_load_cases_by_ids", count_key="cases")
def pg_load_cases_by_ids(settings: Settings, case_ids: list[str]) -> dict[str, Any]:
    """按个例白名单装载 PostgreSQL 权威事实。

    参数说明：
        settings: 项目配置。
        case_ids: Milvus 命中的个例标识列表（保序去重）。
    返回：
        {"cases": [CaseEvidence.to_dict()...]}。
    """
    rows = load_cases_by_ids(settings, case_ids)
    cases = to_case_evidence(rows, {})
    return {"cases": [case.to_dict() for case in cases]}
