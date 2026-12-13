"""轻量、可解释的问题意图解析。

运行期先用确定性规则完成高确定性过滤；指标/灾种/区域别名由
domain/aliases.py 契约补全，地点问句作为升级 Milvus 检索的信号。
"""

from __future__ import annotations

import calendar
import re
from datetime import date

from app.domain.aliases import (
    DISASTER_ALIASES,
    LOCATION_QUESTION_TERMS,
    METRIC_ALIASES,
    REGION_ALIASES,
)
from app.domain.taxonomy import (
    AREA_ALIASES,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
    scan_regions,
)

from .models import MetricFilter, QueryFilters, QueryIntent

_BROAD_DISASTER_PARENTS = {
    "降水": "暴雨",
    "弱降水": "暴雨",
    "雷暴": "雷暴大风",
    "浓雾": "雾",
}
_SIMILAR_TERMS = (
    "相似", "类似", "相像", "同类", "比较", "对比", "异同",
    "像哪", "像什么", "像不像", "像历史上", "有没有类似过程", "有没有相似过程",
    "类似过程", "相似过程", "历史类似", "重演",
)
# 显式"相似个例"请求触发词：不含比较类词（比较/对比/异同）。比较/对比类问题
# 属于库内分析/拆解，由 supervisor 的库内存在性门禁降级处理，不应视为相似个例请求。
_EXPLICIT_SIMILAR_TERMS = tuple(
    term for term in _SIMILAR_TERMS if term not in ("比较", "对比", "异同")
)
# 当前灾害过程描述信号：描述"现在/刚刚发生的实况"（隐式相似个例语义的一部分）。
_CURRENT_EVENT_TERMS = (
    "昨日", "今日", "昨夜", "今晨", "夜间", "白天", "凌晨",
    "实况", "目前", "当前", "出现了", "新过程", "过程描述",
)
# 研判/预判动作信号：要求分析、预警、预报、参考等（隐式相似个例语义的另一部分）。
_ANALYSIS_ACTION_TERMS = (
    "分析", "预警", "预报", "预判", "研判", "建议", "注意",
    "参考", "怎么办", "防范", "应对", "评估",
)
# 具体月日锚点：如“1月3号/3月25日/2025年3月1日”。组合规则命中时，
# 若含日期锚点且无即时性词，视为指代库内已知过程（如上一轮列出的
# “1-3 日雨雪天气过程”），不应判为相似个例匹配。
_DATE_ANCHOR_RE = re.compile(r"(?:20\d{2}年)?\d{1,2}月\d{1,2}[号日]")
# 即时性词：当前过程描述信号（与 _CURRENT_EVENT_TERMS 部分重叠，但刻意不含
# “实况/过程描述”——这些词也可能用于描述历史过程的实况，不能代表“正在发生”）。
_IMMEDIACY_TERMS = (
    "昨日", "昨夜", "今日", "今晨", "夜间", "白天",
    "凌晨", "出现了", "目前", "当前", "新过程",
)

# 比较/多目标语义触发词：命中后把问题拆成多个目标（如“1月与7月比”）。
_COMPARISON_TERMS = ("有什么不同", "有何不同", "差别", "区别", "不同", "对比", "比较")
# “跟…比”模式：跟 + 短句（不含句读） + 比，如“跟7月的灾害次数比”。
_COMPARISON_GE_BI = re.compile(r"跟[^，。？!]{0,20}?比")
_STAT_TERMS = ("统计", "哪些", "多少", "几次", "列出", "汇总", "最多", "最高", "最低")
_COUNT_TERMS = ("几次", "多少次", "多少起", "几起", "多少个")
_CITY_TERMS = ("哪个市", "哪个县", "哪里", "哪个地方", "在哪", "出现在哪")
_STATION_TERMS = ("哪个站", "哪个站点", "哪个观测站")

# 区域契约：显式 filters 清洗时只保留契约内的区域（与 agents/tools/schemas.py 一致）。
_VALID_REGIONS: frozenset[str] = frozenset(
    dict.fromkeys(
        (*SHANXI_CITIES, *PROVINCE_ALIASES, *AREA_ALIASES.keys(),
         *REGION_ALIASES.keys(), *REGION_ALIASES.values(), "山西")
    )
)
# 年份合理区间：防御 Swagger/调用方占位值（如 1900）。
_MIN_YEAR, _MAX_YEAR = 2000, 2100


def is_count_question(text: str) -> bool:
    """判断问题是否询问事件数量（多少次/几起/几个等）。

    参数说明：
        text: 已归一化的用户问题文本。
    返回：
        是计数类问题返回 True，否则返回 False。
    """
    if any(term in text for term in _COUNT_TERMS):
        return True
    # “哪种灾种最多/哪些灾种”类问题需要 PG 计数分组，也属于计数问题。
    return any(
        term in text
        for term in ("哪种灾种最多", "哪些灾种", "哪种灾害最多", "哪些灾害")
    )


def _is_similar_case_intent(text: str, count_question: bool) -> bool:
    """判断问题是否需要相似个例匹配。

    判定分两层：
        1. 显式触发词（相似/类似/像哪次/历史类似/重演等）→ 直接判定；
        2. 组合规则（隐式语义）：当前灾害实况描述（昨日/实况/出现了等）
           + 研判动作（分析/预警/预报/研判等）→ 判定为需要（如"实况+帮我分析并作出预警"）。
    计数类问题即使含部分触发词也优先按计数处理，避免"昨日预警几次"被误判。

    参数说明：
        text: 已归一化的问题文本。
        count_question: 是否已判定为计数类问题。
    返回：
        需要相似个例匹配返回 True，否则返回 False。
    """
    if any(term in text for term in _SIMILAR_TERMS):
        return True
    if count_question:
        return False
    has_event = any(term in text for term in _CURRENT_EVENT_TERMS)
    has_action = any(term in text for term in _ANALYSIS_ACTION_TERMS)
    if not (has_event and has_action):
        return False
    # P2（2026-11-23 修复）：组合规则命中时，若问题含具体月日锚点
    # （如“1月3号/3月25日”）且无即时性词（昨日/今日/出现了等），说明指代的是
    # 库内已知过程（如上一轮列出的“1-3 日雨雪天气过程”），不应判为相似个例匹配；
    # 真正的“当前灾害实况”描述通常带即时性词，不受影响。
    has_immediacy = any(term in text for term in _IMMEDIACY_TERMS)
    if not has_immediacy and _DATE_ANCHOR_RE.search(text):
        return False
    return True


def has_explicit_similar_semantics(text: str) -> bool:
    """是否含显式"相似个例"请求语义（相似/类似/像哪次/重演等）。

    注意：比较类词（比较/对比/异同）不算显式相似请求；比较问题应走库内
    分析/拆解，而不是相似个例匹配。

    参数说明：
        text: 用户问题文本。
    返回：
        命中显式相似触发词返回 True；仅含"分析/预警"等隐式信号返回 False。
    """
    return any(term in text for term in _EXPLICIT_SIMILAR_TERMS)


def has_implicit_similar_signal(text: str) -> bool:
    """是否含隐式相似个例信号（实况描述或研判动作），供 LLM 意图分类兜底判定。

    参数说明：
        text: 已归一化的问题文本。
    返回：
        含实况描述或研判动作信号返回 True，否则返回 False。
    """
    return any(term in text for term in _CURRENT_EVENT_TERMS) or any(
        term in text for term in _ANALYSIS_ACTION_TERMS
    )


def parse_query_intent(
    question: str,
    explicit_filters: QueryFilters | None = None,
    top_k: int = 10,
    memory: dict | None = None,
) -> QueryIntent:
    """从中文自然语言问题解析灾种、区域、时间和指标条件。

    参数说明：
        question: 用户原始问题。
        explicit_filters: API 调用方显式传入的结构化条件；
            先做契约清洗，再与文本推断合并（显式优先、文本补缺）。
        top_k: 默认候选证据数。
        memory: 会话短期记忆注入包；非空时用于识别跨轮指代（如「这8次/上述个例」），
            并把上一轮可用个例引用带入本轮规划。
    返回：
        QueryIntent；无法识别的条件保持为空，交由向量检索处理。
    """
    normalized = _normalize_question(question)
    text_filters = QueryFilters(
        disasters=_extract_disasters(normalized),
        regions=_extract_regions(normalized),
        year=_extract_year(normalized),
        start_date=None,
        end_date=None,
        metrics=_extract_metric_filters(normalized),
    )
    # 文本推断与别名补全无条件执行，显式条件只负责覆盖/补缺。
    text_filters = _with_inferred_dates(text_filters, normalized)
    text_filters = _complete_alias_slots(normalized, text_filters)
    if explicit_filters is not None:
        filters = _merge_filters(
            _sanitize_explicit_filters(explicit_filters), text_filters
        )
    else:
        filters = text_filters
    # 比较/多目标：提取第二时间窗（如“跟7月的…比”中的 7 月），
    # 无法确定第二窗时仅标记 multi_target，交由主 Agent 拆任务。
    comparison_filters, multi_target = _extract_secondary_window(filters, normalized)
    location_question = any(
        term in normalized for term in LOCATION_QUESTION_TERMS
    )
    if any(term in normalized for term in _STATION_TERMS):
        location_level = "station"
    elif any(term in normalized for term in _CITY_TERMS):
        location_level = "city"
    else:
        location_level = ""
    count_question = is_count_question(normalized)

    route = "hybrid"
    if _is_similar_case_intent(normalized, count_question):
        route = "similar_cases"
    elif _has_structured_filters(filters) and any(
        term in normalized for term in _STAT_TERMS
    ):
        route = "structured_cases"
    cross_turn_ref, memory_case_refs = _resolve_cross_turn_ref(normalized, memory)
    return QueryIntent(
        question=question,
        filters=filters,
        route=route,
        top_k=max(1, top_k),
        location_question=location_question,
        location_level=location_level,
        count_question=count_question,
        group_by=_infer_group_by(normalized) if count_question else (),
        metric_codes=filters.metric_codes,
        comparison_filters=comparison_filters,
        multi_target=multi_target,
        cross_turn_ref=cross_turn_ref,
        memory_case_refs=memory_case_refs,
    )


def _resolve_cross_turn_ref(
    normalized: str,
    memory: dict | None,
) -> tuple[bool, tuple[dict, ...]]:
    """识别跨轮指代并携带上一轮可用个例引用。

    判定规则（保守，避免误伤新问题）：
        1. 含指代信号词（这/这些/上述/刚才/上一轮/上面的/那些）且同时含
           数量或个例语义词（次/个/条/个例/灾害/过程）；
        2. 或含「分别描述/逐条/逐个」等要求逐条展开的动词；
        命中且记忆包提供可用个例引用时返回 True 与引用列表。

    参数说明：
        normalized: 已归一化的问题文本。
        memory: 会话短期记忆注入包（含 available_case_refs/previous_turn）。
    返回：
        (是否跨轮指代, 可用个例引用列表)。
    """
    refs = tuple(
        item
        for item in (memory or {}).get("available_case_refs") or []
        if isinstance(item, dict) and (item.get("case_id") or "").strip()
    )
    if not refs:
        return False, ()
    ref_terms = ("这", "这些", "上述", "刚才", "上一轮", "上面", "那些")
    entity_terms = ("次", "个", "条", "个例", "灾害", "过程")
    expand_terms = ("分别描述", "逐条", "逐个", "逐一", "详细说明", "展开")
    has_ref = any(term in normalized for term in ref_terms)
    has_entity = any(term in normalized for term in entity_terms)
    has_expand = any(term in normalized for term in expand_terms)
    if (has_ref and has_entity) or has_expand:
        return True, refs
    return False, ()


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


def _has_structured_filters(filters: QueryFilters) -> bool:
    """判断是否至少有一个可执行的 PostgreSQL 过滤条件。"""
    return bool(
        filters.disasters
        or filters.regions
        or filters.year
        or filters.start_date
        or filters.end_date
        or (filters.start_month_day is not None and filters.end_month_day is not None)
        or filters.metrics
    )


def _normalize_question(question: str) -> str:
    """统一全半角常见符号并清理首尾空白。"""
    return (
        str(question or "").strip()
        .replace("～", "~")
        .replace("—", "-")
        .replace("–", "-")
    )
