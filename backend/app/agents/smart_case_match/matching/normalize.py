"""相似个例输入标准化、日期解析与文本归一化辅助函数。"""

from __future__ import annotations

import re
from datetime import date as date_type
from typing import Any

from .query_taxonomy import AREA_ALIASES, SHANXI_CITIES


DISASTER_TERMS = (
    "雷暴大风", "短时强降水", "大暴雨", "强对流", "强降水", "暴雨", "暴雪", "雨雪",
    "冰雹", "寒潮", "低温", "高温", "沙尘", "霜冻", "降雪", "雷暴", "大风", "雾",
)

# 灾种家族：一个灾种对应的一组相关灾种。
# 用于灾种匹配时做"家族相似度"计算——不是精确匹配但同一家族的也给一定分数。
DISASTER_FAMILY = {
    "雷暴大风": ("雷暴大风", "雷暴", "大风"),
    "短时强降水": ("短时强降水", "强降水", "暴雨"),
    "大暴雨": ("大暴雨", "暴雨", "强降水"),
    "暴雨": ("暴雨", "大暴雨", "强降水", "短时强降水", "降水"),
    "强降水": ("强降水", "短时强降水", "暴雨", "大暴雨", "降水"),
    "强对流": ("强对流", "雷暴", "大风", "冰雹", "短时强降水"),
    "雨雪": ("雨雪", "降雪", "暴雪"),
    "降雪": ("降雪", "雨雪", "暴雪"),
    "暴雪": ("暴雪", "降雪", "雨雪"),
    "寒潮": ("寒潮", "低温", "霜冻"),
    "低温": ("低温", "寒潮", "霜冻"),
    "霜冻": ("霜冻", "低温", "寒潮"),
}

# 标题准入需要识别“降水”等灾种家族里的宽泛名称，但这些词不能进入用户灾种抽取枚举。
# 两套词表分离后，既能接纳“暴雨查询 + 大范围降水过程”，也不会把普通“降水”伪造成新灾种。
TITLE_DISASTER_TERMS = tuple(dict.fromkeys(
    [*DISASTER_TERMS, *(value for family in DISASTER_FAMILY.values() for value in family)]
))


def _split_disaster_types(
    values: list[str],
    source_text: str = "",
    process_name: str = "",
) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    """按原文证据强度划分主次灾种，不对雪、暴雨等任何类别设置固定偏好。"""
    values = _dedupe([str(value).strip() for value in values if str(value).strip()])
    if not values:
        return [], [], {}
    source = str(source_text or "")
    first_sentence = re.split(r"[。！？；]", source, maxsplit=1)[0]
    weak_modifiers = ("弱", "局地", "个别", "短暂", "伴有", "伴随")
    strong_modifiers = ("强", "严重", "大范围", "全省", "主要", "重点", "持续", "显著", "极端")
    raw_scores: dict[str, float] = {}
    mention_counts: dict[str, int] = {}
    for term in values:
        positions = [match.start() for match in re.finditer(re.escape(term), source)]
        # 模型从受控枚举识别出的灾种即使没有逐字出现，也保留一个较低基础权重。
        score = 0.75 if not positions else 1.0
        weighted_mentions = 0.0
        for position in positions:
            window = source[max(0, position - 8):position + len(term) + 8]
            factor = 1.0
            if any(value in window for value in weak_modifiers):
                factor *= 0.55
            if any(value in window for value in strong_modifiers):
                factor *= 1.25
            weighted_mentions += factor
        score += min(3.0, weighted_mentions) * 0.45
        if term in first_sentence:
            score += 0.55
        if term in process_name:
            score += 0.75
        raw_scores[term] = score
        mention_counts[term] = len(positions)
    total = sum(raw_scores.values()) or 1.0
    max_score = max(raw_scores.values())
    # 与最高证据强度接近的灾种共同作为主灾种，复合过程允许多个核心灾种并列。
    primary = [term for term in values if raw_scores[term] >= max_score * 0.72]
    secondary = [term for term in values if term not in primary]
    importance = {
        term: {
            "mention_count": mention_counts[term],
            "evidence_score": round(raw_scores[term], 4),
            "weight": round(raw_scores[term] / total, 6),
            "role": "primary" if term in primary else "secondary",
        }
        for term in values
    }
    return primary, secondary, importance

def normalize_query(request: dict[str, Any]) -> dict[str, Any]:
    """把表单和自然语言补充合并成可计算的查询画像。

    输入可能来自结构化表单、自然语言描述，或两者混合。
    此函数做归一化：抽取灾种、区域、日期，生成统一的 query 结构，
    供后续结构化召回、语义检索等所有节点使用。
    """
    # 把所有文本类字段拼成一段原始描述，用于从中关键词抽取灾种和区域
    raw = " ".join(
        str(request.get(key) or "")
        for key in ("raw_query", "process_name", "date", "observation_description", "circulation_description", "intensity_description")
    ).strip()

    # 先取用户在表单里显式选择的灾种（去重、去空）
    disaster_types = _dedupe([str(item).strip() for item in request.get("disaster_types") or [] if str(item).strip()])
    # 先取用户在表单里显式选择的区域（去重、去空）
    areas = _dedupe([str(item).strip() for item in request.get("affected_areas") or [] if str(item).strip()])

    # 从原始文本中补充识别灾种关键词（没选过的才加）
    for term in DISASTER_TERMS:
        if term in raw and term not in disaster_types and not any(term in selected for selected in disaster_types):
            disaster_types.append(term)

    # 从原始文本中补充识别区域关键词（别名+全省+各地市，没选过的才加）
    for area in list(AREA_ALIASES) + ["全省", "山西省"] + list(SHANXI_CITIES):
        if area in raw and area not in areas:
            areas.append(area)

    # 日期文本：优先用起止日期字段，没有就用整段原文兜底
    date_text = " ".join(str(request.get(key) or "") for key in ("start_date", "end_date", "date"))
    if not date_text:
        date_text = raw

    # 解析开始/结束日期（解析失败返回 None）
    start = _parse_calendar_date(str(request.get("start_date") or "")) or _parse_calendar_date(date_text)
    end = _parse_calendar_date(str(request.get("end_date") or "")) or _parse_range_end(date_text, start)
    end = end or start

    # 从文本中提取涉及的月份列表
    months = _months_from_text(date_text or raw)
    # 如果解析出了精确日期，月份以日期的月份为准（更可靠）
    if start:
        months = [start.month]

    # 拼成一段"查询文本"，供向量检索和 LLM 使用
    # 只保留有内容的字段（以"："结尾说明值为空，跳过）
    query_text = "；".join(
        item for item in (
            "灾种：" + "、".join(disaster_types),
            "区域：" + "、".join(areas),
            "日期：" + date_text,
            "实况：" + str(request.get("observation_description") or ""),
            "环流：" + str(request.get("circulation_description") or ""),
            "强度：" + str(request.get("intensity_description") or ""),
            "指标：" + "；".join(
                f"{key}={value}"
                for key, value in (request.get("metric_descriptions") or {}).items()
            ),
            "补充：" + str(request.get("raw_query") or ""),
        ) if not item.endswith("：")
    )

    # 返回标准化后的查询字典
    # 灾种主次由原文中的提及频率、位置和强弱修饰共同决定，任何灾种都不享有固定优先级。
    importance_text = str(request.get("raw_query") or "").strip() or raw
    primary_disasters, secondary_disasters, disaster_importance = _split_disaster_types(
        disaster_types,
        importance_text,
        str(request.get("process_name") or ""),
    )
    return {
        "process_name": str(request.get("process_name") or "").strip(),   # 过程名称
        "raw_query": raw,                                                  # 合并后的原始文本
        "date_text": date_text.strip(),                                    # 日期描述文本
        "start_date": start.isoformat() if start else "",                  # 标准化开始日期
        "end_date": end.isoformat() if end else "",                        # 标准化结束日期
        "months": months,                                                  # 涉及的月份列表
        "disaster_types": disaster_types,                                  # 灾种列表
        # 主灾种用于准入和高权重评分，伴随灾种保留较低权重，适用于任意复合灾害而不偏向某一类别。
        "primary_disaster_types": primary_disasters,
        "secondary_disaster_types": secondary_disasters,
        "disaster_importance": disaster_importance,
        "affected_areas": areas,                                           # 影响区域列表
        "observation_description": str(request.get("observation_description") or "").strip(),  # 实况描述
        "circulation_description": str(request.get("circulation_description") or "").strip(),  # 环流描述
        "intensity_description": str(request.get("intensity_description") or "").strip(),      # 强度描述
        # 指标是自然语言解析的事实，不参与自由推断；后续候选比较按灾种配置读取。
        "metric_descriptions": {
            str(key): str(value).strip()[:300]
            for key, value in (request.get("metric_descriptions") or {}).items()
            if str(key).strip() and str(value).strip()
        },
        "query_text": query_text,                                          # 拼接好的完整查询文本
        "top_n": 3,                                                         # 固定返回 top3
        "diversity_mode": str(request.get("diversity_mode") or "moderate"),  # 多样性模式
        "include_images": bool(request.get("include_images", True)),       # 是否返回图片
    }

def _expand_areas(values: list[str], treat_shanxi_as_all: bool = False) -> set[str]:
    """把区域列表展开为具体地市集合。

    - "全省" / "山西省" → 展开为全部 11 个地市
    - "晋北""中部"等别名 → 展开为对应的地市
    - 具体市名 → 去掉"市"字后保留
    treat_shanxi_as_all=True 时"山西省"按全省处理，否则忽略
    """
    result: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text == "全省":
            # 全省 → 全部 11 个地市
            result.update(SHANXI_CITIES)
        elif text == "山西省" and not treat_shanxi_as_all:
            # 不把"山西省"当全省时，跳过
            continue
        elif text == "山西省":
            # 把"山西省"当全省 → 全部地市
            result.update(SHANXI_CITIES)
        elif text in AREA_ALIASES:
            # 区域别名 → 展开为对应地市
            result.update(AREA_ALIASES[text])
        else:
            # 具体市名 → 去掉"市"字后加入（统一格式）
            result.add(text.replace("市", ""))
    return result


def _is_province_wide(values: list[str], treat_shanxi_as_all: bool = False) -> bool:
    """判断区域列表是否表示"全省范围"。

    包含"全省"即为全省级tr；eat_shanxi_as_all=True 时"山西省"也算。
    """
    return any(str(value).strip() == "全省" or (treat_shanxi_as_all and str(value).strip() == "山西省") for value in values)


def _months_from_text(text: str) -> list[int]:
    """从文本中正则提取所有月份（1-12），去重保序。

    匹配形如 "7月""12 月" 等格式，用 (?<!\\d) 防止匹配到日期里的数字。
    """
    return _dedupe_int([int(value) for value in re.findall(r"(?<!\d)(\d{1,2})\s*月", text or "") if 1 <= int(value) <= 12])


def _parse_calendar_date(text: str) -> date_type | None:
    """从文本中尝试解析完整年月日。

    依次尝试两种格式：
    1. "2023年7月20日" / "2023-07-20" / "2023/7/20"
    2. "7月20日"（无年份，默认 2000 年）
    解析失败返回 None。
    """
    value = str(text or "").strip()
    # 格式 1：年月日 + 中文/横线/斜线分隔
    match = re.search(r"(20\d{2})\s*[年/-]\s*(\d{1,2})\s*[月/-]\s*(\d{1,2})", value)
    if match:
        return _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    # 格式 2：月日，无年份 → 默认 2000 年
    match = re.search(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日", value)
    if match:
        return _safe_date(2000, int(match.group(1)), int(match.group(2)))
    return None


def _safe_date(year: int, month: int, day: int) -> date_type | None:
    """安全创建 date 对象，非法日期（如 2 月 30 日）返回 None 而非抛异常。"""
    try:
        return date_type(year, month, day)
    except ValueError:
        return None


def _duration_days(start: str, end: str) -> int:
    """根据起止日期字符串计算过程持续天数（含首尾）。

    解析失败或结束早于开始时返回 0。
    """
    left, right = _parse_calendar_date(start), _parse_calendar_date(end)
    return (right - left).days + 1 if left and right and right >= left else 0


def _duration_from_text(text: str) -> int:
    """从日期范围文本中提取过程持续天数。

    匹配 "20日-25日""7月10日至12日" 等格式，取第一个匹配。
    只有单个日期 → 1 天；匹配不到 → 0 天。
    """
    value = str(text or "")
    # 优先按带月份的范围计算，使用 date 相减可以正确处理 7 月 31 日至 8 月 2 日和跨年范围。
    dated_range = re.search(
        r"(?:(?P<year>20\d{2})\s*年\s*)?(?P<start_month>\d{1,2})\s*月\s*(?P<start_day>\d{1,2})\s*(?:日|号)?"
        r"\s*[-~～至到]\s*(?:(?P<end_year>20\d{2})\s*年\s*)?"
        r"(?:(?P<end_month>\d{1,2})\s*月\s*)?(?P<end_day>\d{1,2})\s*(?:日|号)?",
        value,
    )
    if dated_range:
        year = int(dated_range.group("year") or 2000)
        start_month, start_day = int(dated_range.group("start_month")), int(dated_range.group("start_day"))
        end_month, end_day = int(dated_range.group("end_month") or start_month), int(dated_range.group("end_day"))
        start = _safe_date(year, start_month, start_day)
        explicit_end_year = dated_range.group("end_year")
        end_year = int(explicit_end_year) if explicit_end_year else (year + 1 if (end_month, end_day) < (start_month, start_day) else year)
        end = _safe_date(end_year, end_month, end_day)
        if start and end:
            return (end - start).days + 1

    matches = re.findall(r"(\d{1,2})\s*(?:日|号)?\s*[-~～至到]\s*(\d{1,2})\s*(?:日|号)?", value)
    if not matches:
        return 1 if re.search(r"\d{1,2}\s*日", text or "") else 0
    start, end = map(int, matches[0])
    return max(1, end - start + 1)


def _parse_range_end(text: str, start: date_type | None) -> date_type | None:
    """补齐结构化日期文本中的范围结束日，避免自然语言和表单入口的时长特征不一致。"""
    if not start:
        return None
    value = str(text or "")
    cross_month = re.search(
        r"\d{1,2}\s*月\s*\d{1,2}\s*(?:日|号)?\s*[-~～至到]\s*"
        r"(?:(?P<end_year>20\d{2})\s*年\s*)?(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})",
        value,
    )
    if cross_month:
        end_month, end_day = int(cross_month.group("month")), int(cross_month.group("day"))
        # 结构化表单也允许跨年范围，避免 12 月到 1 月时长被错误压缩为一天。
        explicit_end_year = cross_month.group("end_year")
        end_year = int(explicit_end_year) if explicit_end_year else (start.year + 1 if (end_month, end_day) < (start.month, start.day) else start.year)
        return _safe_date(end_year, end_month, end_day)
    same_month = re.search(
        r"\d{1,2}\s*月\s*\d{1,2}\s*(?:日|号)?\s*[-~～至到]\s*(?P<day>\d{1,2})\s*(?:日|号)?",
        value,
    )
    if same_month:
        day = int(same_month.group("day"))
        return _safe_date(start.year, start.month, day) if day >= start.day else None
    return None


def _dedupe(values: list[str]) -> list[str]:
    """字符串列表去重，保持原顺序。用 dict.fromkeys 利用了 Python 3.7+ 字典保序的特性。"""
    return list(dict.fromkeys(values))


def _dedupe_int(values: list[int]) -> list[int]:
    """整数列表去重，保持原顺序。"""
    return list(dict.fromkeys(values))
