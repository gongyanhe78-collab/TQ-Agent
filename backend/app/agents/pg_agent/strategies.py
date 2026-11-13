"""PG 子 Agent 内部策略：槽位补全、时间放宽与反思重写策略菜单。

别名映射统一来自 domain/aliases.py，与运行期意图解析共享同一份契约。
"""

from __future__ import annotations

import re
from typing import Any

from app.domain.aliases import (
    METRIC_ALIASES,
    DISASTER_ALIASES,
    REGION_ALIASES,
    LOCATION_QUESTION_TERMS,
)
from app.services.query.models import MetricFilter, QueryFilters


def complete_slots(
    question: str,
    filters: QueryFilters,
) -> tuple[QueryFilters, dict[str, Any]]:
    """补全意图槽位：别名映射 + 地点问句标记（不改变原始条件含义）。

    参数说明：
        question: 用户原始问题。
        filters: 意图解析产出的结构化条件。
    返回：
        (补全后的 QueryFilters, 槽位补充信息)。
    """
    updates: dict[str, Any] = {}
    metrics = list(filters.metrics)
    disasters = list(filters.disasters)
    regions = list(filters.regions)

    # 指标别名：问题命中别名且该指标尚未加入时补入。
    for alias, code in METRIC_ALIASES.items():
        if alias in question and code not in [m.code for m in metrics]:
            metrics.append(MetricFilter(code=code))
            updates.setdefault("metrics_added", []).append(code)

    # 灾种别名。
    for alias, disaster in DISASTER_ALIASES.items():
        if alias in question and disaster not in disasters:
            disasters.append(disaster)
            updates.setdefault("disasters_added", []).append(disaster)

    # 区域别名。
    for alias, region in REGION_ALIASES.items():
        if alias in question and region not in regions:
            regions.append(region)
            updates.setdefault("regions_added", []).append(region)

    # 地点问句标记。
    if any(term in question for term in LOCATION_QUESTION_TERMS):
        updates["location_question"] = True

    return (
        QueryFilters(
            disasters=tuple(disasters),
            regions=tuple(regions),
            year=filters.year,
            start_date=filters.start_date,
            end_date=filters.end_date,
            start_month_day=filters.start_month_day,
            end_month_day=filters.end_month_day,
            primary_disaster_only=filters.primary_disaster_only,
            metrics=tuple(metrics),
        ),
        updates,
    )


def pick_rewrite_strategy(
    question: str,
    filters: QueryFilters,
    result: dict[str, Any],
) -> str | None:
    """根据第一轮检索结果从策略菜单中选一个重写策略。

    参数说明：
        question: 用户原始问题。
        filters: 当前结构化条件。
        result: 第一轮检索返回的 cases 字典。
    返回：
        策略名；无合适策略返回 None。
    """
    cases = result.get("cases") or []
    if not cases:
        # 无命中：先补灾种（最高收益），再补区域，最后补年份。
        for alias, disaster in DISASTER_ALIASES.items():
            if alias in question and disaster not in filters.disasters:
                return "add_disaster_slot"
        for alias, region in REGION_ALIASES.items():
            if alias in question and region not in filters.regions:
                return "expand_region"
        return "add_year"
    # 有命中但指标不足：补指标槽位后重查。
    for alias, code in METRIC_ALIASES.items():
        if alias in question and code not in [m.code for m in filters.metrics]:
            return "add_metric_slot"
    return None


def apply_rewrite(
    strategy: str,
    question: str,
    filters: QueryFilters,
) -> QueryFilters:
    """执行一个重写策略，返回新的结构化条件。

    参数说明：
        strategy: 策略名（add_disaster_slot / add_metric_slot / expand_region / add_year）。
        question: 用户原始问题。
        filters: 当前结构化条件。
    返回：
        重写后的 QueryFilters。
    """
    disasters = list(filters.disasters)
    regions = list(filters.regions)
    metrics = list(filters.metrics)
    year = filters.year

    if strategy == "add_disaster_slot":
        for alias, disaster in DISASTER_ALIASES.items():
            if alias in question and disaster not in disasters:
                disasters.append(disaster)
                break
    elif strategy == "add_metric_slot":
        for alias, code in METRIC_ALIASES.items():
            if alias in question and code not in [m.code for m in metrics]:
                metrics.append(MetricFilter(code=code))
                break
    elif strategy == "expand_region":
        for alias, region in REGION_ALIASES.items():
            if alias in question and region not in regions:
                regions.append(region)
                break
    elif strategy == "add_year":
        match = re.search(r"(?<!\d)(20\d{2})\s*年", question)
        if match:
            year = int(match.group(1))

    return QueryFilters(
        disasters=tuple(disasters),
        regions=tuple(regions),
        year=year,
        start_date=filters.start_date,
        end_date=filters.end_date,
        start_month_day=filters.start_month_day,
        end_month_day=filters.end_month_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=tuple(metrics),
    )
