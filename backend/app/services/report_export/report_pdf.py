"""报告 PDF 的浏览器与 reportlab 双后端排版实现。"""

from __future__ import annotations

import html
import logging
import re
import shutil
import subprocess
import time
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from app.services.report_export.report_html import (
    _html_document,
    _parse_markdown,
    _plain_text,
)

LOGGER = logging.getLogger("uvicorn.error")


def _find_edge() -> str:
    """定位 Windows Edge/Chrome；部署到无浏览器环境时返回空串触发回退。"""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    return next((item for item in candidates if item and Path(item).is_file()), "")


def _build_with_browser(
    content: str,
    output_path: Path,
    title: str,
    progress_callback,
    edge_path: str,
) -> Path:
    """使用与聊天页面一致的 Markdown HTML 和打印 CSS 生成 A4 PDF。"""
    _notify(progress_callback, 20, "正在读取回答内容")
    output_path = output_path.resolve()
    html_document = _html_document(content, title)
    # 临时文件必须以 .html 结尾，否则 Edge 会按纯文本打印 HTML/CSS 源码。
    html_path = output_path.with_name(f"{output_path.stem}.tmp.html")
    html_path.write_text(html_document, encoding="utf-8")
    try:
        _notify(progress_callback, 48, "正在按页面样式排版 PDF")
        with TemporaryDirectory(
            prefix="message-pdf-edge-",
            dir=output_path.parent,
            ignore_cleanup_errors=True,
        ) as profile_dir:
            if output_path.exists():
                output_path.unlink()
            command = [
                edge_path,
                "--headless=new",
                "--disable-gpu",
                "--disable-extensions",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--user-data-dir={profile_dir}",
                f"--print-to-pdf={output_path}",
                html_path.resolve().as_uri(),
            ]
            subprocess.run(command, check=True, capture_output=True, timeout=90)
            # Windows 上浏览器进程退出与文件句柄刷新可能有极短时间差。
            for _ in range(20):
                if output_path.is_file() and output_path.stat().st_size >= 100:
                    break
                time.sleep(0.1)
        if not output_path.is_file() or output_path.stat().st_size < 100:
            raise RuntimeError("浏览器没有生成有效 PDF")
        _notify(progress_callback, 92, "正在保存 PDF 文件")
        return output_path
    finally:
        try:
            html_path.unlink()
        except OSError:
            pass


def _build_with_reportlab(
    content: str,
    output_path: Path,
    title: str,
    progress_callback=None,
) -> Path:
    """用 reportlab 纯 Python 排版：支持标题、段落、列表与表格。"""
    _notify(progress_callback, 20, "正在读取回答内容")
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    # 使用 Adobe CID 中文字体，PDF 查看器自带渲染，无需携带字体文件。
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    font_name = "STSong-Light"

    def _safe_paragraph(text: str, style) -> Paragraph:
        """畸形标签导致渲染失败时降级为纯文本，保证导出不中断。

        参数说明：
            text: reportlab mini-HTML 或纯文本内容。
            style: 段落样式。
        返回：
            可渲染的 Paragraph 对象。
        """
        try:
            return Paragraph(text, style)
        except Exception as exc:  # noqa: BLE001 - 单段降级，不影响整份导出
            LOGGER.warning("reportlab 段落渲染失败，降级为纯文本：%s", exc)
            return Paragraph(_plain_text(text), style)

    body_style = ParagraphStyle(
        "body",
        fontName=font_name,
        fontSize=10.5,
        leading=16.5,
        alignment=TA_LEFT,
        spaceBefore=3,
        spaceAfter=3,
    )
    title_style = ParagraphStyle(
        "title",
        parent=body_style,
        fontSize=18,
        leading=24,
        spaceAfter=12,
    )
    date_style = ParagraphStyle(
        "date",
        parent=body_style,
        fontSize=9,
        textColor=colors.HexColor("#777771"),
        spaceAfter=16,
    )
    heading_styles = {
        1: ParagraphStyle("h1", parent=body_style, fontSize=16, leading=22, spaceBefore=10, spaceAfter=6),
        2: ParagraphStyle("h2", parent=body_style, fontSize=14, leading=20, spaceBefore=10, spaceAfter=6),
        3: ParagraphStyle("h3", parent=body_style, fontSize=12, leading=18, spaceBefore=8, spaceAfter=4),
    }

    if output_path.exists():
        output_path.unlink()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=17 * mm,
        leftMargin=17 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=title,
    )
    story: list = [
        _safe_paragraph(_inline_to_rl(title), title_style),
        Paragraph(f"生成日期：{date.today().strftime('%Y年%m月%d日')}", date_style),
    ]
    blocks = _parse_markdown(content)
    for block in blocks:
        block_type = str(block.get("type") or "paragraph")
        if block_type == "heading":
            level = min(max(int(block.get("level") or 2), 1), 6)
            style = heading_styles.get(level) or heading_styles[3]
            text = _inline_to_rl(str(block.get("text") or ""))
            story.append(_safe_paragraph(text, style))
        elif block_type == "table":
            headers = [_plain_text(value) for value in block.get("headers") or []]
            rows = [
                [_plain_text(value) for value in row]
                for row in block.get("rows") or []
            ]
            data = [headers] + rows if headers else rows
            table = Table(data, repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0f0ec")),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d8d8d3")),
                        ("FONTNAME", (0, 0), (-1, -1), font_name),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 6))
        else:
            text = _inline_to_rl(str(block.get("text") or ""))
            if text:
                story.append(_safe_paragraph(text, body_style))
    _notify(progress_callback, 60, "正在排版回答内容")
    doc.build(story)
    if not output_path.is_file() or output_path.stat().st_size < 100:
        raise RuntimeError("reportlab 没有生成有效 PDF")
    _notify(progress_callback, 92, "正在保存 PDF 文件")
    return output_path


def _inline_to_rl(value: str) -> str:
    """把 Markdown 行内标记转成 reportlab Paragraph 支持的 mini-HTML。"""
    text = html.escape(str(value or ""), quote=False)
    text = re.sub(
        r"\*\*([^*]+)\*\*|__([^_]+)__",
        lambda m: f"<b>{m.group(1) or m.group(2)}</b>",
        text,
    )
    text = re.sub(
        r"(?<!\*)\*([^*]+)\*(?!\*)",
        lambda m: f"<i>{m.group(1)}</i>",
        text,
    )
    text = re.sub(
        r"`([^`]+)`",
        r'<font face="Courier">\1</font>',
        text,
    )
    return text


def _notify(callback, percent: int, message: str) -> None:
    """把本地排版进度交给统一入口，回调异常不影响文件生成。"""
    if not callable(callback):
        return
    try:
        callback(percent, message)
    except Exception:
        return
