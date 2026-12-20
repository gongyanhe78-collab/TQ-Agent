"""把页面可见 Markdown 转换为报告 HTML 及 Markdown 块解析辅助。"""

from __future__ import annotations

import html
import re
from datetime import date


def _inline_html(value: str) -> str:
    """转义正文并保留粗体、斜体、行内代码和链接。"""
    text = html.escape(str(value or ""), quote=False)
    text = re.sub(
        r"\*\*([^*]+)\*\*|__([^_]+)__",
        lambda m: f"<strong>{m.group(1) or m.group(2)}</strong>",
        text,
    )
    text = re.sub(
        r"(?<!\*)\*([^*]+)\*(?!\*)",
        lambda m: f"<em>{m.group(1)}</em>",
        text,
    )
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    return text


def _parse_markdown(content: str) -> list[dict]:
    """识别标题、列表、段落和 Markdown 表格，同时保持原始出现顺序。"""
    lines = str(content or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[dict] = []
    paragraph: list[str] = []
    index = 0

    def flush_paragraph() -> None:
        """把连续普通文本合并为一个段落。"""
        text = " ".join(item.strip() for item in paragraph if item.strip()).strip()
        if text:
            blocks.append({"type": "paragraph", "text": text})
        paragraph.clear()

    while index < len(lines):
        line = lines[index].strip()
        if not line:
            flush_paragraph()
            index += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            blocks.append(
                {"type": "heading", "level": len(heading.group(1)), "text": heading.group(2)}
            )
            index += 1
            continue
        if _is_table_start(lines, index):
            flush_paragraph()
            headers = _table_cells(lines[index])
            index += 2
            rows: list[list[str]] = []
            while index < len(lines) and "|" in lines[index]:
                cells = _table_cells(lines[index])
                if not cells:
                    break
                if len(cells) < len(headers):
                    cells.extend([""] * (len(headers) - len(cells)))
                rows.append(cells[: len(headers)])
                index += 1
            blocks.append({"type": "table", "headers": headers, "rows": rows})
            continue
        list_item = re.match(r"^\s*(?:[-*+]\s+|(\d+)[.)、]\s*)(.+)$", lines[index])
        if list_item:
            flush_paragraph()
            marker = f"{list_item.group(1)}. " if list_item.group(1) else "• "
            blocks.append({"type": "list", "text": marker + list_item.group(2).strip()})
            index += 1
            continue
        paragraph.append(line)
        index += 1
    flush_paragraph()
    return blocks


def _is_table_start(lines: list[str], index: int) -> bool:
    """判断当前行与下一行是否构成 Markdown 表头。"""
    if index + 1 >= len(lines) or "|" not in lines[index]:
        return False
    separator = lines[index + 1].strip().strip("|")
    cells = [cell.strip() for cell in separator.split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)


def _table_cells(line: str) -> list[str]:
    """拆分 Markdown 表格单元格。"""
    return [cell.strip() for cell in str(line).strip().strip("|").split("|")]


def _plain_text(text: str) -> str:
    """仅移除 Markdown 展示符号，不删除或概括回答内容。"""
    value = str(text or "")
    value = re.sub(r"!\[([^]]*)]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[([^]]+)]\([^)]*\)", r"\1", value)
    value = re.sub(r"(`{1,3}|\*\*|__|~~)", "", value)
    return value.strip()


def _html_document(content: str, title: str) -> str:
    """将页面可见 Markdown 转换为安全的静态 HTML，不调用模型也不补充内容。"""
    blocks = _parse_markdown(content)
    body: list[str] = []
    for block in blocks:
        block_type = str(block.get("type") or "paragraph")
        if block_type == "heading":
            level = min(max(int(block.get("level") or 2), 1), 6)
            body.append(f"<h{level}>{_inline_html(block.get('text', ''))}</h{level}>")
        elif block_type == "table":
            headers = "".join(
                f"<th>{_inline_html(value)}</th>" for value in block.get("headers") or []
            )
            rows = "".join(
                "<tr>"
                + "".join(f"<td>{_inline_html(value)}</td>" for value in row)
                + "</tr>"
                for row in block.get("rows") or []
            )
            body.append(f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>")
        elif block_type == "list":
            body.append(f'<p class="list-item">{_inline_html(block.get("text", ""))}</p>')
        else:
            body.append(f"<p>{_inline_html(block.get('text', ''))}</p>")
    css = """
    @page { size: A4; margin: 18mm 17mm 18mm; }
    html, body { background: #fff; margin: 0; padding: 0; font-family: system-ui, "Microsoft YaHei", sans-serif; }
    .report { max-width: 180mm; margin: 0 auto; }
    .report-title { color: #1f1f1d; font-size: 23px; font-weight: 700; line-height: 1.35; margin: 0 0 8px; }
    .report-date { color: #777771; font-size: 10pt; margin: 0 0 22px; }
    h1, h2, h3, h4, h5, h6 { margin: 16px 0 8px; }
    p { margin: 8px 0; line-height: 1.75; }
    .list-item { margin: 4px 0 4px 18px; }
    table { border-collapse: collapse; width: 100%; margin: 10px 0; }
    th, td { border: 1px solid #d8d8d3; padding: 6px 8px; font-size: 10pt; text-align: left; }
    th { background: #f0f0ec; }
    code { background: #f3f3f0; padding: 1px 4px; border-radius: 4px; }
    """
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{css}</style></head><body>"
        f"<main class='report'><h1 class='report-title'>{html.escape(title)}</h1>"
        f"<p class='report-date'>生成日期：{date.today().strftime('%Y年%m月%d日')}</p>"
        f"<article class='markdown-body'>{''.join(body)}</article></main></body></html>"
    )
