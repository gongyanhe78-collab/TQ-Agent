"""轻量、可解释的问题意图解析。

运行期先用确定性规则完成高确定性过滤；指标/灾种/区域别名由
domain/aliases.py 契约补全，地点问句作为升级 Milvus 检索的信号。
"""

from __future__ import annotations

import re

from app.domain.aliases import LOCATION_QUESTION_TERMS

from .intent_extract import (
    _extract_disasters,
    _extract_metric_filters,
    _extract_regions,
    _extract_year,
    _with_inferred_dates,
)
from .intent_rules import (
    _complete_alias_slots,
    _extract_secondary_window,
    _infer_group_by,
    _merge_filters,
    _sanitize_explicit_filters,
)
from .models import QueryFilters, QueryIntent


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


_STAT_TERMS = ("统计", "哪些", "多少", "几次", "列出", "汇总", "最多", "最高", "最低")
_COUNT_TERMS = ("几次", "多少次", "多少起", "几起", "多少个")
_CITY_TERMS = ("哪个市", "哪个县", "哪里", "哪个地方", "在哪", "出现在哪")
_STATION_TERMS = ("哪个站", "哪个站点", "哪个观测站")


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
