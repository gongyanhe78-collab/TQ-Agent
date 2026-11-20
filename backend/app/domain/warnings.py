"""预警解析与三阶段关联：表格规则解析、章节定位、时间窗阶段划分、灾种/区域置信度。

设计：
    1. 表格规则层负责"时间/种类/内容"三列表格的精确解析（可单测、防幻觉）；
    2. 三阶段划分按"发布时间 + 过程时间窗"判定 prior/during/post，超窗不关联；
    3. 关联置信度按"灾种家族 + 区域交集"组合，月度兜底 confidence=0.2；
    4. 叙述式章节（无表格）由 LLM 兜底解析（见 warnings_llm.py），本模块只负责
       章节定位、规则解析与阶段/置信度计算。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

from .models import CaseWarning, Warning
from .parsing import infer_report_month, split_sections
from .taxonomy import SHANXI_CITIES, expand_disaster_family

# 预警章节标题关键词（一级章节或过程正文尾部的小节标题）。
_WARNING_SECTION_KEYWORDS = ("预报服务情况", "预警服务情况", "预报预警服务情况")

# 预警小节标题行：允许带数字/中文序号前缀（如 "2预报预警服务情况"）。
_WARNING_HEADING_RE = re.compile(
    r"^\s*[0-9一二三四五六七八九十]{0,3}\s*[、.．]?\s*(?:过程)?\s*(预报服务情况|预警服务情况|预报预警服务情况)\s*$"
)

# 表格日期/时间模式。
_MONTH_DAY_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_DAY_ONLY_RE = re.compile(r"^\s*(\d{1,2})\s*日")
_TIME_RE = re.compile(r"(\d{1,2})\s*时\s*(\d{1,2})\s*分|(\d{1,2}):(\d{2})")
# 三列表格表头："时间 种类 内容"（PDF 可能拆字加空格）。
_TABLE_HEADER_RE = re.compile(r"(?:时\s*间|时间)\s*(?:种\s*类|种类)\s*(?:内\s*容|内容)")

# 预警类型与等级：如 "寒潮蓝色预警"、"道路结冰黄色预警（变更）"。
_WARNING_TYPE_RE = re.compile(
    r"(暴雨|大暴雨|强降水|短时强降水|雷暴大风|大风|冰雹|雨雪|降雪|暴雪|寒潮|低温|高温|沙尘|霜冻|雾|道路结冰|雷电|山洪灾害|地质灾害)(蓝|黄|橙|红)色预警"
)
# 预警状态标记：变更/继续发布/升级发布/降级发布/解除。
_WARNING_VARIANT_RE = re.compile(r"[（(]\s*(变更|继续发布|升级发布|降级发布|解除)\s*[）)]")
# PDF 分页标记（read_pdf_document 在页间插入 "===== 第N页 =====），跨页表格单元格会被污染。
_PAGE_MARKER_RE = re.compile(r"=====\s*第\s*\d+\s*页\s*=====")

# 三阶段窗口默认值（单位：天）。
DEFAULT_PRIOR_WINDOW = 3
DEFAULT_POST_WINDOW = 3

# 月度兜底关联置信度。
MONTHLY_CONFIDENCE = 0.2


@dataclass
class WarningSection:
    """一份预警章节的定位与解析结果。

    参数说明：
        context_title: 所属章节标题或过程标题（LLM 提示与关联使用）。
        context_start: 过程开始日期；过程正文尾部章节时为该过程开始日。
        context_end: 过程结束日期；过程正文尾部章节时为该过程结束日。
        format: 章节格式：table（三列表格）/ narrative（叙述式）。
        warnings: 解析出的预警列表。
    """

    context_title: str
    context_start: Optional[date] = None
    context_end: Optional[date] = None
    format: str = "table"
    body: str = ""
    warnings: list[Warning] = field(default_factory=list)


def _is_warning_heading(line: str) -> bool:
    """判断一行是否为预警小节标题行。"""
    return bool(_WARNING_HEADING_RE.match(line.strip()))


def split_warning_parts(
    text: str,
) -> list[tuple[str, Optional[date], Optional[date], str]]:
    """从 PDF 全文定位预警章节，返回 (章节标题, 过程开始日, 过程结束日, 正文)。

    覆盖两类位置：
        1. 一级章节：标题含"预报服务情况/预警服务情况"（如 3 月 "四、3 月预报服务情况"）；
        2. 过程正文尾部：过程正文中出现独立的预警小节标题行（1/2/4/5/6/7 月均为此类）。

    参数说明：
        text: 整份 PDF 的纯文本。
    返回：
        [(章节标题, 过程开始日, 过程结束日, 预警正文)]；无预警章节时返回空列表。
    """
    parts: list[tuple[str, Optional[date], Optional[date], str]] = []
    for title, body in split_sections(text):
        if any(keyword in title for keyword in _WARNING_SECTION_KEYWORDS):
            parts.append((title, None, None, _strip_heading_lines(body)))
            continue
        start, end = _extract_section_date_range(title, body)
        warning_body = _extract_tail_after_heading(body)
        if warning_body:
            parts.append((title, start, end, warning_body))
    return parts


def _strip_heading_lines(body: str) -> str:
    """去掉预警正文开头的重复标题行（如 3 月正文首行又是"预报服务情况"）。"""
    lines = [line for line in body.splitlines() if not _is_warning_heading(line)]
    return "\n".join(lines).strip()


def _extract_tail_after_heading(body: str) -> Optional[str]:
    """从过程正文中截取预警小节标题行之后的内容（截至"小结"前）。"""
    lines = body.splitlines()
    for index, raw in enumerate(lines):
        if _is_warning_heading(raw):
            tail = "\n".join(lines[index + 1 :])
            # 截断到小结章节前，避免把月度小结混入预警正文。
            cut = tail.find("小结")
            if cut >= 0:
                tail = tail[:cut]
            tail = tail.strip()
            return tail or None
    return None


def _extract_section_date_range(
    title: str, body: str
) -> tuple[Optional[date], Optional[date]]:
    """从章节标题/正文解析过程起止日期（复用 parsing.extract_date_range）。"""
    from .parsing import extract_date_range

    start, end = extract_date_range(title)
    if start is None:
        start, end = extract_date_range(body[:300])
    return start, end


def parse_warning_table(
    body: str,
    report_month: Optional[int],
    year: int = 2025,
    source_pdf: str = "",
) -> list[Warning]:
    """规则解析"时间/种类/内容"三列预警表格。

    参数说明：
        body: 预警章节正文（不含标题行）。
        report_month: 报告月份（无月字段的日期兜底）。
        year: 默认年份。
        source_pdf: 来源 PDF 文件名。
    返回：
        Warning 列表；无法识别类型（如"重要气象信息"）的条目被跳过。
    """
    # 无"时间 种类 内容"表头视为叙述式章节，避免把叙述里的日期+预警字样误检为表格。
    if not _TABLE_HEADER_RE.search(body):
        return []
    warnings: list[Warning] = []
    for entry_text in _iter_table_entries(body, report_month):
        warning = _parse_table_entry(entry_text, report_month, year, source_pdf)
        if warning is not None:
            warnings.append(warning)
    return warnings


def _iter_table_entries(body: str, report_month: Optional[int]) -> list[str]:
    """按日期行切分表格条目；返回每个条目的完整文本。"""
    entries: list[str] = []
    current: list[str] = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or _is_warning_heading(line):
            continue
        if _starts_with_date(line, report_month):
            if current:
                entries.append("\n".join(current))
            current = [line]
        elif current:
            current.append(line)
    if current:
        entries.append("\n".join(current))
    return entries


# 条目起始日期行：日期必须位于行首（允许 "2025年" 前缀），避免正文含日期被误判。
_DATE_LINE_RE = re.compile(r"^\s*(?:\d{4}\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def _starts_with_date(line: str, report_month: Optional[int]) -> bool:
    """判断一行是否为新预警条目的起始日期行。"""
    if _DATE_LINE_RE.match(line):
        return True
    if report_month is not None:
        match = _DAY_ONLY_RE.match(line)
        if match and 1 <= int(match.group(1)) <= 31:
            return True
    return False


def _parse_table_entry(
    entry_text: str,
    report_month: Optional[int],
    year: int,
    source_pdf: str,
) -> Optional[Warning]:
    """解析单个表格条目：日期/时间/类型/等级/状态/区域/正文。"""
    # 去掉跨页产生的分页标记，避免污染区域/正文字段。
    entry_text = _PAGE_MARKER_RE.sub("", entry_text)
    # 压缩文本去掉空格/换行（6 月表格类型是拆字格式："大 风 蓝 色\n预警"）。
    compact = _compact(entry_text)
    type_match = _WARNING_TYPE_RE.search(compact)
    if not type_match:
        # 非预警条目（如"重要气象信息"）直接跳过。
        return None
    issue_time = _extract_issue_time(entry_text, report_month, year)
    variant_match = _WARNING_VARIANT_RE.search(compact)
    area_match = re.search(r"预警区域[:：]?\s*(.*?)(?=预计|$)", compact)
    content_start = compact.find("预计")
    content = compact[content_start:] if content_start >= 0 else ""
    area_text = area_match.group(1).strip() if area_match else ""
    # 去掉单元格内混入的时刻与"发布XX预警"等噪音（跨页单元格会把时刻插入区域中间），
    # 保留纯区域列表。
    area_text = re.sub(r"\d{1,2}时\d{1,2}分", "", area_text)
    area_text = re.split(r"发布", area_text, maxsplit=1)[0].strip()
    return Warning(
        warning_type=type_match.group(1),
        level=type_match.group(2) + "色",
        issue_time=issue_time,
        variant=variant_match.group(1) if variant_match else None,
        area_text=area_text,
        content=content[:1000],
        source_pdf=source_pdf,
        month_report=f"{year:04d}-{report_month:02d}" if report_month else None,
        is_attached=False,
    )


def _compact(text: str) -> str:
    """去掉文本中的空白（含空格/换行），用于拆字格式的类型匹配。"""
    return re.sub(r"\s+", "", text)


def _extract_issue_time(
    entry_text: str, report_month: Optional[int], year: int
) -> Optional[datetime]:
    """从条目文本抽取发布时间；缺月用报告月份兜底，缺时刻用 00:00。"""
    month = None
    day = None
    month_day = _MONTH_DAY_RE.search(entry_text)
    if month_day:
        month = int(month_day.group(1))
        day = int(month_day.group(2))
    else:
        day_match = _DAY_ONLY_RE.search(entry_text)
        if day_match:
            month = report_month
            day = int(day_match.group(1))
    if month is None or day is None:
        return None
    hour = minute = 0
    time_match = _TIME_RE.search(entry_text)
    if time_match:
        if time_match.group(3):
            hour = int(time_match.group(3))
            minute = int(time_match.group(4))
        else:
            hour = int(time_match.group(1))
            minute = int(time_match.group(2))
    try:
        return datetime(year, month, day, hour, minute)
    except ValueError:
        return None


def compute_warning_phase(
    issue_date: Optional[date],
    start_date: Optional[date],
    end_date: Optional[date],
    prior_window: int = DEFAULT_PRIOR_WINDOW,
    post_window: int = DEFAULT_POST_WINDOW,
) -> Optional[str]:
    """按发布时间与过程时间窗判定预警阶段。

    规则：
        start - prior_window <= issue_date < start      -> prior（灾前）
        start <= issue_date <= end                      -> during（灾中）
        end < issue_date <= end + post_window           -> post（灾后）
        早于前窗或晚于后窗                              -> None（不关联）

    参数说明：
        issue_date: 预警发布日期。
        start_date: 过程开始日期。
        end_date: 过程结束日期。
        prior_window: 灾前窗口天数。
        post_window: 灾后窗口天数。
    返回：
        prior/during/post；无法判定时返回 None。
    """
    if issue_date is None or start_date is None:
        return None
    end = end_date or start_date
    if issue_date < start_date - timedelta(days=prior_window):
        return None
    if issue_date < start_date:
        return "prior"
    if issue_date <= end:
        return "during"
    if issue_date <= end + timedelta(days=post_window):
        return "post"
    return None


def warning_disaster_matches(warning_type: str, case_disasters: list[str]) -> bool:
    """判断预警灾种与过程灾种是否同族（用于关联置信度）。"""
    if not case_disasters:
        return False
    warning_family = set(expand_disaster_family(warning_type))
    return any(
        warning_family & set(expand_disaster_family(disaster))
        for disaster in case_disasters
    )


def warning_region_matches(area_text: str, case_regions: list[str]) -> bool:
    """判断预警区域与过程区域是否有交集（全省预警视为命中所有过程）。"""
    if not area_text:
        return False
    if "全省" in area_text:
        return True
    joined_regions = "".join(case_regions)
    for region in case_regions:
        if region in area_text:
            return True
    for city in SHANXI_CITIES:
        if city in area_text and city in joined_regions:
            return True
    return False


def associate_warnings_to_cases(
    warnings: list[Warning],
    cases: list[dict],
    prior_window: int = DEFAULT_PRIOR_WINDOW,
    post_window: int = DEFAULT_POST_WINDOW,
) -> list[CaseWarning]:
    """把预警按时间窗 + 灾种/区域匹配关联到个例，产出 CaseWarning 列表。

    参数说明：
        warnings: 待关联的预警列表。
        cases: 个例摘要字典（需含 case_id/title/start_date/end_date/disasters/regions）。
        prior_window: 灾前窗口天数。
        post_window: 灾后窗口天数。
    返回：
        关联结果列表；phase 为 prior/during/post，超窗条目不关联。
    """
    links: list[CaseWarning] = []
    for warning in warnings:
        if warning.issue_time is None:
            continue
        issue_date = warning.issue_time.date()
        for case in cases:
            phase = compute_warning_phase(
                issue_date,
                case.get("start_date"),
                case.get("end_date"),
                prior_window,
                post_window,
            )
            if phase is None:
                continue
            disasters = [str(item) for item in case.get("disasters", [])]
            regions = [str(item) for item in case.get("regions", [])]
            family_ok = warning_disaster_matches(warning.warning_type, disasters)
            region_ok = warning_region_matches(warning.area_text, regions)
            if family_ok and region_ok:
                confidence = 0.90
            elif family_ok:
                confidence = 0.75
            else:
                confidence = 0.50
            links.append(
                CaseWarning(
                    case_id=case.get("case_id"),
                    warning_type=warning.warning_type,
                    level=warning.level,
                    issue_time=warning.issue_time,
                    relation="temporal",
                    phase=phase,
                    confidence=confidence,
                    source_text=warning.content[:200],
                )
            )
    return links


def dedupe_case_warnings(links: list[CaseWarning]) -> list[CaseWarning]:
    """按 (case_id, warning_type, issue_time) 去重，保留置信度最高的一条。"""
    best: dict[tuple, CaseWarning] = {}
    for link in links:
        key = (link.case_id, link.warning_type, link.issue_time)
        existing = best.get(key)
        if existing is None or (link.confidence or 0) > (existing.confidence or 0):
            best[key] = link
    return list(best.values())


def parse_pdf_warnings(
    text: str,
    source_pdf: str = "",
    year: int = 2025,
) -> list[WarningSection]:
    """解析整份 PDF 的预警章节（规则层，不含 LLM 兜底）。

    参数说明：
        text: PDF 纯文本。
        source_pdf: 来源 PDF 文件名。
        year: 默认年份。
    返回：
        WarningSection 列表；每个章节含定位上下文与规则解析出的预警。
    """
    report_month = infer_report_month(source_pdf)
    sections: list[WarningSection] = []
    for title, start, end, body in split_warning_parts(text):
        warnings = parse_warning_table(body, report_month, year, source_pdf)
        # 表格解析无结果视为叙述式章节，交由 LLM 兜底。
        fmt = "table" if warnings else "narrative"
        sections.append(
            WarningSection(
                context_title=title,
                context_start=start,
                context_end=end,
                format=fmt,
                body=body,
                warnings=warnings,
            )
        )
    return sections

def apply_llm_fallback(
    sections: list[WarningSection],
    source_pdf: str = "",
    year: int = 2025,
    use_llm: bool = True,
) -> list[WarningSection]:
    """对叙述式章节应用 LLM 兜底解析（P2）。

    参数说明：
        sections: parse_pdf_warnings 产出的章节列表。
        source_pdf: 来源 PDF 文件名。
        year: 默认年份。
        use_llm: 是否调用 LLM；False 时叙述式章节保持空预警（纯规则模式）。
    返回：
        填充分支后的章节列表；table 章节保持不变。
    """
    if not use_llm:
        return sections
    from .warnings_llm import extract_warnings_llm

    report_month = infer_report_month(source_pdf)
    for section in sections:
        if section.format != "narrative" or not section.body:
            continue
        section.warnings = extract_warnings_llm(
            body=section.body,
            report_month=report_month,
            year=year,
            source_pdf=source_pdf,
            context_title=section.context_title,
            default_date=section.context_start,
        )
    return sections
