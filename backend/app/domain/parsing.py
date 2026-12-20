"""PDF 文本解析：过程切分、标题/日期抽取、灾种与区域识别（规则为主）。"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Optional

from .chunking import build_text_chunks, metric_source_text, weather_facts_text
from .metrics_parser import extract_metrics
from .models import CaseDisaster, CaseRecord, CaseRegion, ParsedCase
from .taxonomy import STANDARD_DISASTER_TYPES, scan_regions

# 非过程章节标题（月度报告的固定章节，不当作天气过程）。
_NON_PROCESS_TITLES = ("预报服务情况", "预警服务情况", "小结", "天气气候概况", "月内天气概况")

# 章节标题：中文序号（一、二、…），如 "一、1 月 11日降雪天气过程"。
_SECTION_RE = re.compile(r"^\s*([一二三四五六七八九十]{1,3})\s*[、.．]\s*(.+)$")

# 月份与日期模式。
_MONTH_RE = re.compile(r"(\d{1,2})\s*月")
_DAY_RANGE_RE = re.compile(
    r"([1-9]|[12]\d|3[01])\s*(?:日)?\s*(?:～|~|-|至)\s*([1-9]|[12]\d|3[01])\s*日"
)
_DAY_SINGLE_RE = re.compile(r"([1-9]|[12]\d|3[01])\s*日")


def parse_iso_date(value: Any) -> date | None:
    """把 ISO 日期字符串或 date 对象统一解析为 date。

    参数说明：
        value: 日期对象或 ISO 日期字符串，也兼容带时间部分的 ISO 文本。
    返回：
        date 对象；空值或无法解析时返回 None。
    """
    if not value:
        return None
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def split_sections(text: str) -> list[tuple[str, str]]:
    """按中文序号章节标题把 PDF 文本切分为 (标题, 正文) 列表。

    参数说明：
        text: 整份 PDF 的纯文本。
    返回：
        [(章节标题, 章节正文)]，按出现顺序；含非过程章节（如"预报服务情况"）。
    """
    sections: list[tuple[str, str]] = []
    current_title = ""
    current_body: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m = _SECTION_RE.match(line)
        if m:
            if current_title:
                sections.append((current_title, "\n".join(current_body).strip()))
            current_title = m.group(2).strip()
            current_body = []
        else:
            current_body.append(raw_line)
    if current_title:
        sections.append((current_title, "\n".join(current_body).strip()))
    return [(title, body) for title, body in sections if title]


def split_processes(text: str) -> list[tuple[str, str]]:
    """从 PDF 文本中提取天气过程章节，过滤非过程章节。

    参数说明：
        text: 整份 PDF 的纯文本。
    返回：
        [(过程标题, 过程正文)]。
    """
    result = []
    for title, body in split_sections(text):
        if any(keyword in title for keyword in _NON_PROCESS_TITLES):
            continue
        result.append((title, body))
    return result


def extract_date_range(
    text: str,
    fallback_year: int = 2025,
    default_month: Optional[int] = None,
) -> tuple[Optional[date], Optional[date]]:
    """从标题/正文首段中抽取起止日期（当前支持同月内过程）。

    参数说明：
        text: 过程标题或正文首段，如 "1 月 23-26日雨雪寒潮大风天气过程"、
            "3 月 1-3 日我省出现…"。
        fallback_year: 缺少年份时的默认年份（7 份 PDF 均为 2025 年）。
        default_month: 文本中无月份时的兜底月份（通常来自 PDF 报告月份）。
    返回：
        (开始日期, 结束日期)；无法解析返回 (None, None)。
    """
    month_m = _MONTH_RE.search(text)
    month = int(month_m.group(1)) if month_m else default_month
    if month is None:
        return None, None
    day_range = _DAY_RANGE_RE.search(text)
    if day_range:
        start_day, end_day = int(day_range.group(1)), int(day_range.group(2))
    else:
        day_single = _DAY_SINGLE_RE.search(text)
        if not day_single:
            return None, None
        start_day = end_day = int(day_single.group(1))
    try:
        start = date(fallback_year, month, start_day)
        end = date(fallback_year, month, end_day)
    except ValueError:
        return None, None
    return start, end


def infer_report_month(source_pdf: str) -> Optional[int]:
    """从 PDF 文件名推断报告月份。

    支持两种命名：山西省2025年1月天气过程总结.pdf → 1；
    FST2025-3.pdf → 3；无法识别返回 None。

    参数说明：
        source_pdf: PDF 文件名。
    返回：
        报告月份（1~12）；无法识别返回 None。
    """
    if not source_pdf:
        return None
    m = re.search(r"(\d{1,2})\s*月", source_pdf)
    if m:
        return int(m.group(1))
    m = re.search(r"FST2025[-_]?(\d{1,2})", source_pdf)
    if m:
        return int(m.group(1))
    return None


def extract_disaster_types(title: str, text: str = "") -> tuple[str, list[str]]:
    """从标题与正文中抽取灾种，返回 (主灾种, 灾种列表)。

    规则：
        1. 主灾种取标题中第一个命中的标准灾种；
        2. 标题无标准灾种时，取正文中出现频次最高的标准灾种；
        3. 灾种列表包含标题与正文命中的所有标准灾种（去重，标题优先）。

    参数说明：
        title: 过程标题。
        text: 过程正文（可为空）。
    返回：
        (主灾种名, 标准灾种列表)；无法识别时主灾种为 ""。
    """
    title_hits = _scan_disasters(title)
    text_hits = _scan_disasters(text) if text else []
    text_counts = _count_disasters(text) if text else {}
    primary = (
        title_hits[0]
        if title_hits
        else (max(text_counts, key=text_counts.get) if text_counts else "")
    )
    ordered: list[str] = []
    seen: set[str] = set()
    for code in [*title_hits, *text_hits]:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return primary, ordered


def _scan_disasters(text: str) -> list[str]:
    """扫描文本，返回命中的标准灾种（按首次出现位置排序）。

    长词优先扫描（"短时强降水"不因包含"强降水"而重复），
    命中后按原文出现位置排序，保证主灾种为标题中第一个出现的灾种。
    """
    hits: list[tuple[int, str]] = []
    rest = text
    for code in sorted(STANDARD_DISASTER_TYPES, key=len, reverse=True):
        idx = rest.find(code)
        if idx >= 0:
            hits.append((idx, code))
            rest = rest.replace(code, "", 1)
    hits.sort(key=lambda item: item[0])
    return [code for _idx, code in hits]


def _count_disasters(text: str) -> dict[str, int]:
    """统计文本中各标准灾种的出现频次（长词优先，避免子串重复计数）。

    参数说明：
        text: 待统计文本。
    返回：
        {灾种名: 出现次数}。
    """
    counts: dict[str, int] = {}
    rest = text
    for code in sorted(STANDARD_DISASTER_TYPES, key=len, reverse=True):
        n = rest.count(code)
        if n:
            counts[code] = n
            rest = rest.replace(code, "")
    return counts


def parse_pdf_text(text: str, source_pdf: str = "", year: int = 2025) -> list[ParsedCase]:
    """把整份 PDF 文本解析为 ParsedCase 列表（构建器入库前的中间结果）。

    参数说明：
        text: PDF 纯文本。
        source_pdf: 来源 PDF 文件名（写入个例）。
        year: 默认年份。
    返回：
        ParsedCase 列表；非过程章节被跳过。
    """
    parsed_cases: list[ParsedCase] = []
    for title, body in split_processes(text):
        # 日期解析三级兜底：标题 → 正文首段 → 报告月份（标题含日期范围时）
        report_month = infer_report_month(source_pdf)
        start, end = extract_date_range(title, year)
        if start is None:
            start, end = extract_date_range(body[:300], year)
        if start is None and report_month is not None:
            start, end = extract_date_range(title, year, default_month=report_month)
        month = start.month if start else None
        case = CaseRecord(
            title=title,
            source_pdf=source_pdf,
            year=year,
            months=[month] if month else [],
            start_date=start,
            end_date=end,
            summary=body[:500] or title,
            weather_facts=body[:500] or title,
            confidence=1.0,
        )
        parsed = ParsedCase(case=case, full_text=body)
        parsed.chunks = build_text_chunks(parsed)
        evidence_text = weather_facts_text(parsed)
        primary, disaster_codes = extract_disaster_types(title, evidence_text)
        for code in disaster_codes:
            parsed.disasters.append(CaseDisaster(
                disaster_name=code,
                is_primary=(code == primary),
                source_text=title if code in title else body[:80],
            ))
        for name, kind in scan_regions(title + "\n" + evidence_text[:500]):
            parsed.regions.append(CaseRegion(
                region_name=name,
                scope="whole" if kind == "province" else "partial",
                source_text=title,
            ))
        parsed.metrics = extract_metrics(metric_source_text(parsed))
        parsed_cases.append(parsed)
    return parsed_cases
