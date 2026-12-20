"""查询意图的显式条件清洗、合并、别名补全与比较窗口规则。"""

from __future__ import annotations

import calendar
import re
from datetime import date

from app.domain.aliases import DISASTER_ALIASES, METRIC_ALIASES, REGION_ALIASES
from app.domain.taxonomy import (
    AREA_ALIASES,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
)

from .models import MetricFilter, QueryFilters


# 比较/多目标语义触发词：命中后把问题拆成多个目标（如“1月与7月比”）。
_COMPARISON_TERMS = ("有什么不同", "有何不同", "差别", "区别", "不同", "对比", "比较")
# “跟…比”模式：跟 + 短句（不含句读） + 比，如“跟7月的灾害次数比”。
_COMPARISON_GE_BI = re.compile(r"跟[^，。？!]{0,20}?比")


# 区域契约：显式 filters 清洗时只保留契约内的区域（与 agents/tools/schemas.py 一致）。
_VALID_REGIONS: frozenset[str] = frozenset(
    dict.fromkeys(
        (*SHANXI_CITIES, *PROVINCE_ALIASES, *AREA_ALIASES.keys(),
         *REGION_ALIASES.keys(), *REGION_ALIASES.values(), "山西")
    )
)
# 年份合理区间：防御 Swagger/调用方占位值（如 1900）。
_MIN_YEAR, _MAX_YEAR = 2000, 2100


def _infer_group_by(text: str) -> tuple[str, ...]:
    """从计数类问题推断受约束分组维度。

    参数说明：
        text: 已归一化的问题文本。
    返回：
        分组维度元组（disaster/month/region/year 的子集）。
    """
    if any(term in text for term in ("哪种灾种", "哪些灾种", "什么灾种", "哪类灾种")):
        return ("disaster",)
    # “暴雨和高温各几次”类：明确灾种 + 各几次，同样按灾种分组统计。
    if any(term in text for term in ("各几次", "各多少", "分别几次", "分别多少")):
        return ("disaster",)
    if any(term in text for term in ("哪些月份", "哪个月", "几月")):
        return ("month",)
    if any(term in text for term in ("哪些区域", "哪个区域", "哪些市", "哪个市")):
        return ("region",)
    return ()


def _sanitize_explicit_filters(filters: QueryFilters) -> QueryFilters:
    """清洗 API 显式条件：丢弃契约外的灾种/区域/指标与明显占位值。

    参数说明：
        filters: API 调用方传入的显式结构化条件。
    返回：
        清洗后的 QueryFilters；被丢弃的维度由调用方回退到文本推断。
    """
    disasters = tuple(
        item for item in filters.disasters if item in STANDARD_DISASTER_TYPES
    )
    regions = tuple(item for item in filters.regions if item in _VALID_REGIONS)
    metrics = tuple(
        item for item in filters.metrics if item.code in METRIC_DEFINITIONS
    )
    year = filters.year if (
        filters.year is not None and _MIN_YEAR <= filters.year <= _MAX_YEAR
    ) else None
    start_date, end_date = filters.start_date, filters.end_date
    if start_date and end_date and start_date > end_date:
        start_date = end_date = None
    today = date.today()
    # 今天/未来日期视为 Swagger 自动填充的占位值（灾害个例均为过去），丢弃后回退文本。
    if start_date and start_date >= today:
        start_date = None
    if end_date and end_date >= today:
        end_date = None
    return QueryFilters(
        disasters=disasters,
        regions=regions,
        year=year,
        start_date=start_date,
        end_date=end_date,
        start_month_day=filters.start_month_day,
        end_month_day=filters.end_month_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=metrics,
    )


def _merge_filters(
    explicit: QueryFilters, text: QueryFilters
) -> QueryFilters:
    """合并显式条件与文本推断：显式优先、文本补缺，避免占位污染。

    参数说明：
        explicit: 清洗后的显式条件。
        text: 文本推断条件。
    返回：
        合并后的 QueryFilters。
    """
    if explicit.start_month_day is not None and explicit.end_month_day is not None:
        start_month_day, end_month_day = explicit.start_month_day, explicit.end_month_day
    else:
        start_month_day, end_month_day = text.start_month_day, text.end_month_day
    if explicit.start_date is not None or explicit.end_date is not None:
        start_date, end_date = explicit.start_date, explicit.end_date
    else:
        start_date, end_date = text.start_date, text.end_date
    return QueryFilters(
        disasters=explicit.disasters or text.disasters,
        regions=explicit.regions or text.regions,
        year=explicit.year if explicit.year is not None else text.year,
        start_date=start_date,
        end_date=end_date,
        start_month_day=start_month_day,
        end_month_day=end_month_day,
        primary_disaster_only=explicit.primary_disaster_only,
        metrics=explicit.metrics or text.metrics,
    )


def _complete_alias_slots(text: str, filters: QueryFilters) -> QueryFilters:
    """用别名契约补全指标、灾种与区域槽位。"""
    metrics = list(filters.metrics)
    disasters = list(filters.disasters)
    regions = list(filters.regions)
    for alias, code in METRIC_ALIASES.items():
        if alias in text and code not in [m.code for m in metrics]:
            metrics.append(MetricFilter(code=code))
    for alias, disaster in DISASTER_ALIASES.items():
        if alias in text and disaster not in disasters:
            disasters.append(disaster)
    for alias, region in REGION_ALIASES.items():
        if alias in text and region not in regions:
            regions.append(region)
    return QueryFilters(
        disasters=tuple(disasters),
        regions=tuple(regions),
        year=filters.year,
        start_date=filters.start_date,
        end_date=filters.end_date,
        start_month_day=filters.start_month_day,
        end_month_day=filters.end_month_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=tuple(metrics),
    )


def _has_comparison_semantics(text: str) -> bool:
    """判断文本是否含比较/多目标语义。

    参数说明：
        text: 已归一化的问题文本。
    返回：
        命中“有什么不同/差别/区别/对比/比较”或“跟…比”模式时返回 True。
    """
    return any(term in text for term in _COMPARISON_TERMS) or bool(
        _COMPARISON_GE_BI.search(text)
    )


def _extract_secondary_window(
    filters: QueryFilters, text: str
) -> tuple[QueryFilters | None, bool]:
    """抽取比较/多目标场景下的第二时间窗。

    参数说明：
        filters: 主时间窗（已由 _with_inferred_dates 填充）。
        text: 已归一化的问题文本。
    返回：
        (comparison_filters, multi_target)：
        comparison_filters 为第二时间窗对应的 QueryFilters；无法确定
        单一第二窗时为 None。multi_target 表示问题是否含比较语义。
    """
    if not _has_comparison_semantics(text):
        return None, False
    # 收集文本中所有月份，跳过主窗已消费的月份（含跨月主窗）。
    primary_lo = _month_of_month_day(filters.start_month_day)
    primary_hi = _month_of_month_day(filters.end_month_day)
    secondary_months: list[int] = []
    for match in re.finditer(r"(\d{1,2})\s*月", text):
        month = int(match.group(1))
        if month < 1 or month > 12:
            continue
        if primary_lo is not None and primary_hi is not None:
            lo, hi = min(primary_lo, primary_hi), max(primary_lo, primary_hi)
            if lo <= month <= hi:
                continue
        if month not in secondary_months:
            secondary_months.append(month)
    if not secondary_months:
        # 比较语义但无明确第二时间窗：仅标记多目标，交给主 Agent 拆任务。
        return None, True
    # 比较对象通常出现在句末/连接词之后，取最后一个作为第二时间窗。
    secondary_month = secondary_months[-1]
    year = filters.year
    end_day = calendar.monthrange(year, secondary_month)[1] if year else 31
    comparison = QueryFilters(
        disasters=filters.disasters,
        regions=filters.regions,
        year=year,
        start_date=date(year, secondary_month, 1) if year else None,
        end_date=date(year, secondary_month, end_day) if year else None,
        start_month_day=secondary_month * 100 + 1,
        end_month_day=secondary_month * 100 + end_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=filters.metrics,
    )
    return comparison, True


def _month_of_month_day(month_day: int | None) -> int | None:
    """从 MMDD 整数（如 701）提取月份数字；为空时返回 None。"""
    if month_day is None:
        return None
    return month_day // 100
