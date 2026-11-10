"""按个例切分文本块：小节识别、层级标题、长度控制与句间重叠。"""

from __future__ import annotations

import re

from .models import ParsedCase, TextChunk

# 单块最大字符数；目标块长为 400~600 字，短段落保持原样。
MAX_CHUNK_CHARS = 600

# PDF 页码标记，如 "===== 第19页 ====="，不进入分块正文。
_PAGE_MARKER_RE = re.compile(r"^\s*=+\s*第\s*\d+\s*页\s*=+\s*$")

# 小节标题前的编号，如 "1."、"2、"、"（1）"、"五、"，仅在候选标题匹配时剥离。
_SECTION_NUMBER_RE = re.compile(
    r"^(?:"
    r"[（(]\s*[一二三四五六七八九十\d]{1,3}\s*[）)]"
    r"|[一二三四五六七八九十]{1,3}\s*[、.．]"
    r"|\d{1,2}\s*[、.．]"
    r"|\d{1,2}\s+"
    r"|\d{1,2}(?=[\u4e00-\u9fff])"
    r")\s*"
)

# 小节标题关键词到 chunk_type 的映射；按顺序匹配，较具体的规则放前面。
_SECTION_TYPE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "weather_facts",
        ("天气实况", "实况描述", "过程特征及实况", "过程实况", "天气实况及影响"),
    ),
    (
        "circulation",
        ("环流形势", "环流形式", "流型配置", "天气成因", "影响系统", "环流分析"),
    ),
    (
        "forecast",
        (
            "预报偏差",
            "预报及服务难点",
            "预报预警服务情况",
            "预报服务",
            "预报情况",
            "模式检验",
        ),
    ),
    ("warning", ("预警服务", "预警发布", "预警情况")),
    ("summary", ("小结", "总结", "过程小结", "摘要")),
)


def _match_section_heading(line: str) -> tuple[str, str] | None:
    """识别小节标题，返回 (chunk_type, 规范化标题)。

    参数说明：
        line: PDF 文本中的一行。
    返回：
        命中时返回小节类型与去掉编号/冒号的标题；否则返回 None。
    """
    raw = line.strip()
    if not raw or len(raw) > 40 or raw.endswith("。"):
        return None

    candidate = _SECTION_NUMBER_RE.sub("", raw).strip().rstrip("：:")
    if not candidate:
        return None

    for chunk_type, keywords in _SECTION_TYPE_RULES:
        for keyword in keywords:
            is_heading_phrase = (
                candidate.startswith(keyword)
                and not re.search(r"\s", candidate)
                and len(candidate) <= 30
            )
            if candidate == keyword or is_heading_phrase:
                return chunk_type, candidate
    return None


def _join_wrapped_lines(lines: list[str]) -> str:
    """合并 PDF 的软换行，中文直接相连，英文/数字边界补一个空格。"""
    parts: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not parts:
            parts.append(line)
        elif re.search(r"[A-Za-z0-9]$", parts[-1]) and re.match(r"^[A-Za-z0-9]", line):
            parts.append(" " + line)
        else:
            parts.append(line)
    return re.sub(r"[ \t]+", " ", "".join(parts)).strip()


def _iter_sections(text: str) -> list[tuple[str, str, str]]:
    """把过程正文拆成 (小节标题, chunk_type, 正文) 列表。

    参数说明：
        text: 单个天气过程的完整正文。
    返回：
        按原文顺序排列的小节列表；没有小节标题时返回一个标题为空的小节。
    """
    sections: list[tuple[str, str, str]] = []
    current_title = ""
    current_type = "weather_facts"
    buffer: list[str] = []

    def flush() -> None:
        """把当前缓冲区写入结果列表。"""
        content = _join_wrapped_lines(buffer)
        if content:
            sections.append((current_title, current_type, content))

    for raw_line in text.splitlines():
        if _PAGE_MARKER_RE.match(raw_line):
            continue
        heading = _match_section_heading(raw_line)
        if heading:
            flush()
            current_type, current_title = heading
            buffer = []
        else:
            buffer.append(raw_line)
    flush()

    if not sections:
        content = _join_wrapped_lines(text.splitlines())
        if content:
            sections.append(("", "weather_facts", content))
    return sections


def _split_sentences(text: str) -> list[str]:
    """按中文/英文句末标点切句，保留标点。"""
    return [
        part.strip()
        for part in re.split(r"(?<=[。！？；!?;])", text)
        if part.strip()
    ]


def _hard_split(text: str, limit: int) -> list[str]:
    """把超长句按固定长度硬切，保证单块不超过上限。"""
    return [text[start : start + limit] for start in range(0, len(text), limit)]


def _split_section_text(text: str) -> list[str]:
    """把一个小节切成不超过上限的块，并在相邻块之间重叠一句。

    参数说明：
        text: 小节正文。
    返回：
        分块正文列表；单块长度不超过 MAX_CHUNK_CHARS。
    """
    sentences: list[str] = []
    for sentence in _split_sentences(text):
        if len(sentence) <= MAX_CHUNK_CHARS:
            sentences.append(sentence)
        else:
            sentences.extend(_hard_split(sentence, MAX_CHUNK_CHARS))

    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for sentence in sentences:
        if current and current_length + len(sentence) > MAX_CHUNK_CHARS:
            chunks.append("".join(current))
            overlap = current[-1]
            if len(overlap) + len(sentence) <= MAX_CHUNK_CHARS:
                current = [overlap, sentence]
                current_length = len(overlap) + len(sentence)
            else:
                current = [sentence]
                current_length = len(sentence)
        else:
            current.append(sentence)
            current_length += len(sentence)
    if current:
        chunks.append("".join(current))
    return chunks


def build_text_chunks(parsed_case: ParsedCase) -> list[TextChunk]:
    """按个例生成文本块列表。

    参数说明：
        parsed_case: 单个天气过程的解析结果；只使用该对象自身的正文，
            因此不会与其他个例混合。
    返回：
        TextChunk 列表；每块带 case_id、case_code、层级 title 与类型内 seq。
    """
    case = parsed_case.case
    text = parsed_case.full_text or case.weather_facts or case.summary
    if not text:
        return []

    chunks: list[TextChunk] = []
    seq_by_type: dict[str, int] = {}
    for section_title, chunk_type, section_text in _iter_sections(text):
        seq = seq_by_type.get(chunk_type, 0)
        for content in _split_section_text(section_text):
            seq += 1
            title = f"{case.title} -> {section_title}" if section_title else case.title
            chunks.append(
                TextChunk(
                    chunk_type=chunk_type,
                    content=content,
                    title=title,
                    seq=seq,
                    case_id=case.case_id,
                    case_code=case.case_code,
                    char_count=len(content),
                )
            )
        seq_by_type[chunk_type] = seq
    return chunks


def chunk_text_by_types(parsed_case: ParsedCase, chunk_types: set[str]) -> str:
    """拼接指定类型的文本块，供灾种/指标抽取限定证据范围。"""
    text = "\n".join(
        chunk.content
        for chunk in parsed_case.chunks
        if chunk.chunk_type in chunk_types
    )
    return text or parsed_case.full_text


def metric_source_text(parsed_case: ParsedCase) -> str:
    """指标抽取只使用实况与环流分析，排除预报检验和小结。"""
    return chunk_text_by_types(parsed_case, {"weather_facts", "circulation"})


def weather_facts_text(parsed_case: ParsedCase) -> str:
    """灾种与区域抽取只使用天气实况，避免小结中的泛化描述污染个例。"""
    return chunk_text_by_types(parsed_case, {"weather_facts"})
