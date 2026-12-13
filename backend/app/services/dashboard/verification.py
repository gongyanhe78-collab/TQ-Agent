"""预警反馈判定引擎（纯逻辑，不依赖数据库）。

输入为标准化后的预警列表与过程列表，输出命中/空报/漏报汇总、市×逐日热力图、
前中后对比明细与命中率趋势。判定口径（业务已确认）：
    1. 生效窗口 = 发布日 + 次日（"前一日预报下一日"）；
    2. 同日同灾种多发合并取最高等级（蓝<黄<橙<红），跨天变更/升级按最新一条续算窗口；
    3. "解除"类预警视为解除，不再预报（生效窗口为空）；
    4. 区域粒度：预警区域中出现城市名即算覆盖该市；
    5. 漏报按"有实况但无预警的过程数"（过程级）统计。
"""

from __future__ import annotations

import calendar
from datetime import date, datetime, timedelta
from typing import Any, Optional

from app.domain.region_parse import expand_case_cities, parse_warning_cities
from app.domain.taxonomy import SHANXI_CITIES, expand_disaster_family

# 预警等级强度：蓝 < 黄 < 橙 < 红，用于同日同灾种合并取最高。
LEVEL_RANK: dict[str, int] = {"蓝色": 1, "黄色": 2, "橙色": 3, "红色": 4}

# 预警类型不在 DISASTER_FAMILY 时的家族补充（如"道路结冰"与降雪/雨雪同族）。
_WARNING_FAMILY_EXTRA: dict[str, tuple[str, ...]] = {
    "道路结冰": ("道路结冰", "降雪", "雨雪", "暴雪", "低温"),
    "雷电": ("雷电", "雷暴", "强对流"),
}

# 解除标记关键词：出现即视为警报解除，不再预报。
_DISMISS_MARKS = ("解除",)


def warning_family(warning_type: str) -> set[str]:
    """返回预警类型的家族灾种集合（含家族补充映射）。

    参数说明：
        warning_type: 预警种类名，如 "暴雨" / "道路结冰"。
    返回：
        家族灾种集合；未知类型返回自身。
    """
    if warning_type in _WARNING_FAMILY_EXTRA:
        return set(_WARNING_FAMILY_EXTRA[warning_type])
    return set(expand_disaster_family(warning_type))


def _to_date(value: Any) -> Optional[date]:
    """把 date/datetime/字符串统一转为 date。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def effective_days(warning: Any) -> list[date]:
    """计算预警生效日列表：发布日 + 次日；"解除"类预警生效窗口为空。

    参数说明：
        warning: 预警对象，需含 issue_time（datetime/date）与 variant（str|None）。
    返回：
        生效日列表；发布时间缺失或解除类预警返回空列表。
    """
    issue_time = getattr(warning, "issue_time", None)
    variant = getattr(warning, "variant", None) or ""
    if issue_time is None:
        return []
    issue_date = _to_date(issue_time)
    if issue_date is None:
        return []
    if any(mark in str(variant) for mark in _DISMISS_MARKS):
        return []
    return [issue_date, issue_date + timedelta(days=1)]


def build_effective_warnings(
    warnings: list[Any],
) -> dict[tuple[date, str], Any]:
    """按 (生效日, 灾种) 合并预警，返回该日该灾种的有效预警。

    合并规则：
        1. 同日同灾种多发 → 取最高等级（蓝<黄<橙<红），同级取最新发布；
        2. 跨天变更/升级 → 该日优先取当天发布的（按最新一条续算窗口）。

    参数说明：
        warnings: 预警列表（需含 issue_time/warning_type/level/variant）。
    返回：
        {(生效日, 灾种): 有效预警}；解除类预警不会进入映射。
    """
    by_key: dict[tuple[date, str], list[Any]] = {}
    for warning in warnings:
        for day in effective_days(warning):
            key = (day, str(getattr(warning, "warning_type", "")))
            by_key.setdefault(key, []).append(warning)
    effective: dict[tuple[date, str], Any] = {}
    for (day, wtype), group in by_key.items():
        # 优先当天发布（跨天变更/升级时最新一条续算窗口）。
        same_day = [w for w in group if _to_date(getattr(w, "issue_time", None)) == day]
        pool = same_day or group
        effective[(day, wtype)] = max(
            pool,
            key=lambda w: (
                LEVEL_RANK.get(str(getattr(w, "level", "")), 0),
                getattr(w, "issue_time", datetime.min),
            ),
        )
    return effective


def build_actuals(cases: list[dict]) -> dict[tuple[date, str], set[str]]:
    """由过程列表派生 (日期, 市) 的实况灾种集合。

    口径：过程在 [start_date, end_date] 内每天、其覆盖市集合内每市，
    均视为发生该过程的全部灾种。

    参数说明：
        cases: 过程列表，每项需含 start_date/end_date/regions/disasters。
    返回：
        {(日期, 市名): 灾种集合}。
    """
    actuals: dict[tuple[date, str], set[str]] = {}
    for case in cases:
        start = _to_date(case.get("start_date"))
        end = _to_date(case.get("end_date")) or start
        if start is None:
            continue
        cities = expand_case_cities([str(r) for r in case.get("regions", [])])
        if not cities:
            cities = set(SHANXI_CITIES)
        disasters = {str(d) for d in case.get("disasters", [])}
        day = start
        while day <= end:
            for city in cities:
                actuals.setdefault((day, city), set()).update(disasters)
            day += timedelta(days=1)
    return actuals


def verify_warning(
    warning: Any,
    actuals: dict[tuple[date, str], set[str]],
) -> tuple[str, Optional[tuple[date, str]]]:
    """判定单条预警：命中（生效日内覆盖市有匹配实况）或空报。

    参数说明：
        warning: 预警对象（含 area_text/warning_type/issue_time/variant）。
        actuals: build_actuals 产出的实况事实。
    返回：
        ("hit"|"false_alarm", 首个命中 (日期, 市名) 或 None)。
    """
    cities = parse_warning_cities(getattr(warning, "area_text", ""))
    family = warning_family(str(getattr(warning, "warning_type", "")))
    for city in cities:
        for day in effective_days(warning):
            actual = actuals.get((day, city), set())
            if actual and (family & actual):
                return "hit", (day, city)
    return "false_alarm", None


def _case_overlaps_month(case: dict, month: str) -> bool:
    """判断过程时间窗是否与指定月份（YYYY-MM）有交集。"""
    start = _to_date(case.get("start_date"))
    end = _to_date(case.get("end_date")) or start
    if start is None:
        return False
    year, m = int(month[:4]), int(month[5:7])
    month_start = date(year, m, 1)
    month_end = date(year, m, calendar.monthrange(year, m)[1])
    return start <= month_end and end >= month_start


def has_covering_warning(case: dict, warnings: list[Any]) -> bool:
    """判断过程是否存在覆盖其区域且灾种匹配的生效预警。

    参数说明：
        case: 过程字典（含 start_date/end_date/regions/disasters）。
        warnings: 全部预警列表。
    返回：
        存在覆盖预警返回 True，否则 False。
    """
    case_cities = expand_case_cities([str(r) for r in case.get("regions", [])])
    case_disasters = {str(d) for d in case.get("disasters", [])}
    start = _to_date(case.get("start_date"))
    end = _to_date(case.get("end_date")) or start
    if start is None or not case_disasters:
        return False
    for warning in warnings:
        if getattr(warning, "issue_time", None) is None:
            continue
        days = effective_days(warning)
        if not any(start <= d <= end for d in days):
            continue
        w_cities = parse_warning_cities(getattr(warning, "area_text", ""))
        if not (w_cities & case_cities):
            continue
        if warning_family(str(getattr(warning, "warning_type", ""))) & case_disasters:
            return True
    return False


def monthly_verification(
    month: str,
    warnings: list[Any],
    cases: list[dict],
) -> dict:
    """月度预警反馈汇总：发布数/命中/空报/漏报过程数/命中率。

    参数说明：
        month: 月份，格式 YYYY-MM。
        warnings: 全部预警列表。
        cases: 全部过程列表。
    返回：
        {month, issued, hit, false_alarm, miss, hit_rate}。
    """
    month_warnings = [
        w for w in warnings
        if _to_date(getattr(w, "issue_time", None)) is not None
        and _to_date(getattr(w, "issue_time", None)).strftime("%Y-%m") == month
    ]
    actuals = build_actuals(cases)
    hit = sum(1 for w in month_warnings if verify_warning(w, actuals)[0] == "hit")
    issued = len(month_warnings)
    false_alarm = issued - hit
    miss = sum(
        1
        for c in cases
        if _case_overlaps_month(c, month) and not has_covering_warning(c, warnings)
    )
    hit_rate = round(hit / issued * 100, 1) if issued else 0.0
    return {
        "month": month,
        "issued": issued,
        "hit": hit,
        "false_alarm": false_alarm,
        "miss": miss,
        "hit_rate": hit_rate,
    }


def heatmap_verification(
    month: str,
    warnings: list[Any],
    cases: list[dict],
) -> dict:
    """市×逐日 预警/实况 对照热力图。

    单元格取值：hit（命中）/ partial（部分命中）/ warning（预警·空报候选）/
    actual（实况·漏报候选）/ none（无）。

    参数说明：
        month: 月份，格式 YYYY-MM。
        warnings: 全部预警列表。
        cases: 全部过程列表。
    返回：
        {month, days, matrix}，matrix 为 {市名: {日期: 结果}}。
    """
    effective = build_effective_warnings(warnings)
    actuals = build_actuals(cases)
    year, m = int(month[:4]), int(month[5:7])
    days = [
        date(year, m, d)
        for d in range(1, calendar.monthrange(year, m)[1] + 1)
    ]
    matrix: dict[str, dict[str, str]] = {}
    for city in SHANXI_CITIES:
        row: dict[str, str] = {}
        for day in days:
            covered = [
                warning
                for (dd, _wtype), warning in effective.items()
                if dd == day
                and city in parse_warning_cities(getattr(warning, "area_text", ""))
            ]
            actual = actuals.get((day, city), set())
            if covered and actual:
                if any(
                    warning_family(str(getattr(w, "warning_type", ""))) & actual
                    for w in covered
                ):
                    row[day.isoformat()] = "hit"
                else:
                    row[day.isoformat()] = "partial"
            elif covered:
                row[day.isoformat()] = "warning"
            elif actual:
                row[day.isoformat()] = "actual"
            else:
                row[day.isoformat()] = "none"
        matrix[city] = row
    return {
        "month": month,
        "days": [d.isoformat() for d in days],
        "matrix": matrix,
    }


def find_related_case(warning: Any, cases: list[dict]) -> Optional[dict]:
    """找与预警关联的过程（中·过程实况）。

    匹配规则：预警发布日落在过程时间窗 ±1 天内，且区域或灾种至少一项匹配；
    多个匹配时取时间距离最近的过程。

    参数说明：
        warning: 预警对象。
        cases: 全部过程列表。
    返回：
        最匹配的过程字典；无匹配返回 None。
    """
    issue_date = _to_date(getattr(warning, "issue_time", None))
    if issue_date is None:
        return None
    w_cities = parse_warning_cities(getattr(warning, "area_text", ""))
    family = warning_family(str(getattr(warning, "warning_type", "")))
    best: Optional[dict] = None
    best_gap: Optional[int] = None
    for case in cases:
        start = _to_date(case.get("start_date"))
        end = _to_date(case.get("end_date")) or start
        if start is None:
            continue
        if not (start - timedelta(days=1) <= issue_date <= end + timedelta(days=1)):
            continue
        case_cities = expand_case_cities([str(r) for r in case.get("regions", [])])
        case_disasters = {str(d) for d in case.get("disasters", [])}
        region_ok = bool(w_cities & case_cities)
        disaster_ok = bool(family & case_disasters)
        if not (region_ok or disaster_ok):
            continue
        # 时间距离：发布日到过程窗口的绝对距离（窗口内为 0）。
        if issue_date < start:
            gap = (start - issue_date).days
        elif issue_date > end:
            gap = (issue_date - end).days
        else:
            gap = 0
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best = case
    return best


def detail_verification(
    month: str,
    warnings: list[Any],
    cases: list[dict],
) -> list[dict]:
    """前中后对比明细：该月每条预警 + 关联过程实况 + 判定结果。

    参数说明：
        month: 月份，格式 YYYY-MM。
        warnings: 全部预警列表。
        cases: 全部过程列表。
    返回：
        [{warning: {...}, case: {...}|None, result: "hit"|"false_alarm"}]。
    """
    actuals = build_actuals(cases)
    items: list[dict] = []
    for warning in warnings:
        issue_date = _to_date(getattr(warning, "issue_time", None))
        if issue_date is None or issue_date.strftime("%Y-%m") != month:
            continue
        result, _hit_on = verify_warning(warning, actuals)
        case = find_related_case(warning, cases)
        raw_time = getattr(warning, "issue_time", None)
        items.append(
            {
                "warning": {
                    "warning_id": str(getattr(warning, "warning_id", "")),
                    "issue_time": (
                        raw_time.strftime("%Y-%m-%d %H:%M")
                        if isinstance(raw_time, datetime)
                        else str(raw_time or "")[:16]
                    ),
                    "warning_type": str(getattr(warning, "warning_type", "")),
                    "level": str(getattr(warning, "level", "")),
                    "variant": getattr(warning, "variant", None) or "",
                    "area_text": str(getattr(warning, "area_text", "")),
                    "month_report": getattr(warning, "month_report", None) or "",
                },
                "case": (
                    {
                        "case_id": str(case.get("case_id", "")),
                        "title": str(case.get("title", "")),
                        "start_date": (
                            _to_date(case.get("start_date")).isoformat()
                            if _to_date(case.get("start_date")) else ""
                        ),
                        "end_date": (
                            _to_date(case.get("end_date")).isoformat()
                            if _to_date(case.get("end_date")) else ""
                        ),
                        "disasters": [str(d) for d in case.get("disasters", [])],
                        "regions": [str(r) for r in case.get("regions", [])],
                    }
                    if case is not None else None
                ),
                "result": result,
            }
        )
    return items


def trend_verification(
    warnings: list[Any],
    cases: list[dict],
) -> list[dict]:
    """命中率趋势：按预警发布月份排序的月度汇总列表。

    参数说明：
        warnings: 全部预警列表。
        cases: 全部过程列表。
    返回：
        [{month, issued, hit, false_alarm, miss, hit_rate}]。
    """
    months = sorted(
        {
            _to_date(getattr(w, "issue_time", None)).strftime("%Y-%m")
            for w in warnings
            if _to_date(getattr(w, "issue_time", None)) is not None
        }
    )
    return [monthly_verification(m, warnings, cases) for m in months]
