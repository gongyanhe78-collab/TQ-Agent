"""自然语言问题中的灾种、区域、年份、指标与日期条件抽取。"""

from __future__ import annotations

import calendar
import re
from datetime import date

from app.domain.taxonomy import (
    METRIC_DEFINITIONS,
    STANDARD_DISASTER_TYPES,
    scan_regions,
)

from .models import MetricFilter, QueryFilters


_BROAD_DISASTER_PARENTS = {
    "降水": "暴雨",
    "弱降水": "暴雨",
    "雷暴": "雷暴大风",
    "浓雾": "雾",
}


def _extract_disasters(text: str) -> tuple[str, ...]:
    """按最长词优先抽取灾种，并把宽泛词映射到标准灾种。"""
    remaining = text
    # 指标名称可能包含灾种字样（如"极大风速"含"大风"），先屏蔽避免误判。
    for _code, definition in sorted(
        METRIC_DEFINITIONS.items(),
        key=lambda item: len(item[1][0]),
        reverse=True,
    ):
        remaining = remaining.replace(definition[0], " ")
    found: list[str] = []
    candidates = sorted(
        (*STANDARD_DISASTER_TYPES, *_BROAD_DISASTER_PARENTS),
        key=len,
        reverse=True,
    )
    for candidate in candidates:
        if candidate not in remaining:
            continue
        found.append(_BROAD_DISASTER_PARENTS.get(candidate, candidate))
        remaining = remaining.replace(candidate, " ")
    return tuple(dict.fromkeys(found))


def _extract_regions(text: str) -> tuple[str, ...]:
    """抽取区域词，并去掉被更长区域名包含的短词。"""
    names = [name for name, _kind in scan_regions(text)]
    longest_first = sorted(dict.fromkeys(names), key=len, reverse=True)
    accepted: list[str] = []
    for name in longest_first:
        if not any(name in existing for existing in accepted):
            accepted.append(name)
    order = {name: index for index, name in enumerate(names)}
    return tuple(sorted(accepted, key=lambda name: order.get(name, 999)))


def _extract_year(text: str) -> int | None:
    """抽取四位数年份。"""
    match = re.search(r"(?<!\d)(20\d{2})\s*年", text)
    return int(match.group(1)) if match else None


def _extract_metric_filters(text: str) -> tuple[MetricFilter, ...]:
    """按指标中文名抽取指标，并识别紧邻的最小/最大阈值。"""
    remaining = text
    metrics: list[MetricFilter] = []
    definitions = sorted(
        METRIC_DEFINITIONS.items(),
        key=lambda item: len(item[1][0]),
        reverse=True,
    )
    for code, definition in definitions:
        name = definition[0]
        position = remaining.find(name)
        if position < 0:
            continue
        tail = remaining[position + len(name) : position + len(name) + 24]
        min_value, max_value = _extract_threshold(tail)
        metrics.append(MetricFilter(code=code, min_value=min_value, max_value=max_value))
        remaining = remaining[:position] + " " * len(name) + remaining[position + len(name) :]
    return tuple(metrics)


def _extract_threshold(text: str) -> tuple[float | None, float | None]:
    """从指标词后的短窗口中提取阈值比较关系。"""
    number = r"(-?\d+(?:\.\d+)?)"
    greater = re.search(rf"(?:超过|大于|不低于|达到|≥|>)\s*{number}", text)
    if greater:
        return float(greater.group(1)), None
    less = re.search(rf"(?:低于|小于|不超过|不足|≤|<)\s*{number}", text)
    if less:
        return None, float(less.group(1))
    return None, None


def _with_inferred_dates(filters: QueryFilters, text: str) -> QueryFilters:
    """抽取单日、同月日期范围、纯月份或跨月范围；无年份时保留 MMDD。"""
    day_match = re.search(
        r"(\d{1,2})\s*月\s*(\d{1,2})\s*日?"
        r"(?:\s*(?:-|~|至|到)\s*(\d{1,2})\s*日?)?",
        text,
    )
    if day_match:
        month = int(day_match.group(1))
        start_day = int(day_match.group(2))
        end_day = int(day_match.group(3) or start_day)
        return _apply_month_day(filters, month, start_day, end_day)
    # 纯月份或跨月："2025年7月"、"3月到5月"。
    month_match = re.search(
        r"(\d{1,2})\s*月(?:\s*(?:-|~|至|到)\s*(\d{1,2})\s*月)?",
        text,
    )
    if not month_match:
        return filters
    month = int(month_match.group(1))
    end_month = int(month_match.group(2) or month)
    return _apply_month(filters, month, end_month)


def _apply_month_day(
    filters: QueryFilters, month: int, start_day: int, end_day: int
) -> QueryFilters:
    """应用同月日期窗口（MMDD + 有年份时转 start_date/end_date）。"""
    start_month_day = month * 100 + start_day
    end_month_day = month * 100 + end_day
    start_date: date | None = None
    end_date: date | None = None
    if filters.year:
        try:
            start_date = date(filters.year, month, start_day)
            end_date = date(filters.year, month, end_day)
        except ValueError:
            return filters
    return QueryFilters(
        disasters=filters.disasters,
        regions=filters.regions,
        year=filters.year,
        start_date=start_date,
        end_date=end_date,
        start_month_day=start_month_day,
        end_month_day=end_month_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=filters.metrics,
    )


def _apply_month(
    filters: QueryFilters, month: int, end_month: int
) -> QueryFilters:
    """应用纯月份或跨月窗口（月初 1 号起、月末止）。"""
    start_month_day = month * 100 + 1
    year = filters.year
    end_day = calendar.monthrange(year, end_month)[1] if year else 31
    end_month_day = end_month * 100 + end_day
    start_date: date | None = None
    end_date: date | None = None
    if year:
        try:
            start_date = date(year, month, 1)
            end_date = date(year, end_month, end_day)
        except ValueError:
            return filters
    return QueryFilters(
        disasters=filters.disasters,
        regions=filters.regions,
        year=filters.year,
        start_date=start_date,
        end_date=end_date,
        start_month_day=start_month_day,
        end_month_day=end_month_day,
        primary_disaster_only=filters.primary_disaster_only,
        metrics=filters.metrics,
    )
