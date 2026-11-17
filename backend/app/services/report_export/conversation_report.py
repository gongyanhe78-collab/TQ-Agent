"""把会话中已展示的 Markdown 回答排版为 A4 PDF（纯 Python，可离线）。

渲染后端按可用性自动选择：
1. 本机 Edge/Chrome headless（与聊天页面共享 HTML/CSS 语义，本地开发优先）；
2. reportlab 纯 Python 排版（容器/无浏览器环境兜底，内置中文 CID 字体）。

不读取证据、图片或隐藏分析字段，只排版页面可见正文。
"""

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

LOGGER = logging.getLogger("uvicorn.error")


class ConversationReportBuilder:
    """把单条助手回答的 Markdown 正文排版为 PDF。

    参数说明：
        report_title: 报告标题。
        progress_callback: 可选进度回调（percent, message）。
    """

    def __init__(self) -> None:
        """初始化渲染器，不预加载第三方库。"""
        self._reportlab_available: bool | None = None

    def build(
        self,
        answer: str,
        output_path: Path,
        report_title: str,
        progress_callback=None,
    ) -> Path:
        """按照回答原始顺序排版一次，禁止补充或改写正文。

        参数说明：
            answer: 助手回答 Markdown 正文。
            output_path: 输出 PDF 路径。
            report_title: 报告标题。
        返回：
            生成的 PDF 路径。
        抛出：
            ValueError: 回答为空。
            RuntimeError: 所有渲染后端均不可用或渲染失败。
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        title = str(report_title or "气象灾害分析报告").strip()
        content = str(answer or "").strip()
        if not content:
            raise ValueError("上一轮页面回答为空，无法生成简易报告")

        edge_path = self._find_edge()
        if edge_path:
            try:
                return self._build_with_browser(
                    content, output_path, title, progress_callback, edge_path
                )
            except Exception as exc:  # noqa: BLE001 - 浏览器渲染失败时回退纯 Python
                LOGGER.warning("浏览器 PDF 渲染失败，回退 reportlab：%s", exc)

        if self._reportlab_available is not False:
            try:
                return self._build_with_reportlab(
                    content, output_path, title, progress_callback
                )
            except Exception as exc:  # noqa: BLE001 - 统一转为报告导出失败
                LOGGER.warning("reportlab 渲染失败：%s", exc)
                self._reportlab_available = False
                raise RuntimeError(f"PDF 渲染失败：{exc}") from exc
        raise RuntimeError("没有可用的 PDF 渲染后端（浏览器与 reportlab 均不可用）")

    # ---------- 浏览器后端 ----------

    @staticmethod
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
        self,
        content: str,
        output_path: Path,
        title: str,
        progress_callback,
        edge_path: str,
    ) -> Path:
        """使用与聊天页面一致的 Markdown HTML 和打印 CSS 生成 A4 PDF。"""
        self._notify(progress_callback, 20, "正在读取回答内容")
        output_path = output_path.resolve()
        html_document = self._html_document(content, title)
        # 临时文件必须以 .html 结尾，否则 Edge 会按纯文本打印 HTML/CSS 源码。
        html_path = output_path.with_name(f"{output_path.stem}.tmp.html")
        html_path.write_text(html_document, encoding="utf-8")
        try:
            self._notify(progress_callback, 48, "正在按页面样式排版 PDF")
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
            self._notify(progress_callback, 92, "正在保存 PDF 文件")
            return output_path
        finally:
            try:
                html_path.unlink()
            except OSError:
                pass

    @classmethod
    def _html_document(cls, content: str, title: str) -> str:
        """将页面可见 Markdown 转换为安全的静态 HTML，不调用模型也不补充内容。"""
        blocks = cls._parse_markdown(content)
        body: list[str] = []
        for block in blocks:
            block_type = str(block.get("type") or "paragraph")
            if block_type == "heading":
                level = min(max(int(block.get("level") or 2), 1), 6)
                body.append(f"<h{level}>{cls._inline_html(block.get('text', ''))}</h{level}>")
            elif block_type == "table":
                headers = "".join(
                    f"<th>{cls._inline_html(value)}</th>" for value in block.get("headers") or []
                )
                rows = "".join(
                    "<tr>"
                    + "".join(f"<td>{cls._inline_html(value)}</td>" for value in row)
                    + "</tr>"
                    for row in block.get("rows") or []
                )
                body.append(f"<table><thead><tr>{headers}</tr></thead><tbody>{rows}</tbody></table>")
            elif block_type == "list":
                body.append(f'<p class="list-item">{cls._inline_html(block.get("text", ""))}</p>')
            else:
                body.append(f"<p>{cls._inline_html(block.get('text', ''))}</p>")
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

    # ---------- reportlab 后端 ----------

    def _build_with_reportlab(
        self,
        content: str,
        output_path: Path,
        title: str,
        progress_callback=None,
    ) -> Path:
        """用 reportlab 纯 Python 排版：支持标题、段落、列表与表格。"""
        self._notify(progress_callback, 20, "正在读取回答内容")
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
                return Paragraph(self._plain_text(text), style)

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
            _safe_paragraph(self._inline_to_rl(title), title_style),
            Paragraph(f"生成日期：{date.today().strftime('%Y年%m月%d日')}", date_style),
        ]
        blocks = self._parse_markdown(content)
        for block in blocks:
            block_type = str(block.get("type") or "paragraph")
            if block_type == "heading":
                level = min(max(int(block.get("level") or 2), 1), 6)
                style = heading_styles.get(level) or heading_styles[3]
                text = self._inline_to_rl(str(block.get("text") or ""))
                story.append(_safe_paragraph(text, style))
            elif block_type == "table":
                headers = [self._plain_text(value) for value in block.get("headers") or []]
                rows = [
                    [self._plain_text(value) for value in row]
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
                text = self._inline_to_rl(str(block.get("text") or ""))
                if text:
                    story.append(_safe_paragraph(text, body_style))
        self._notify(progress_callback, 60, "正在排版回答内容")
        doc.build(story)
        if not output_path.is_file() or output_path.stat().st_size < 100:
            raise RuntimeError("reportlab 没有生成有效 PDF")
        self._notify(progress_callback, 92, "正在保存 PDF 文件")
        return output_path

    @staticmethod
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

    # ---------- Markdown 解析（与页面语义一致） ----------

    @staticmethod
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

    @classmethod
    def _parse_markdown(cls, content: str) -> list[dict]:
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
            if cls._is_table_start(lines, index):
                flush_paragraph()
                headers = cls._table_cells(lines[index])
                index += 2
                rows: list[list[str]] = []
                while index < len(lines) and "|" in lines[index]:
                    cells = cls._table_cells(lines[index])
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

    @staticmethod
    def _is_table_start(lines: list[str], index: int) -> bool:
        """判断当前行与下一行是否构成 Markdown 表头。"""
        if index + 1 >= len(lines) or "|" not in lines[index]:
            return False
        separator = lines[index + 1].strip().strip("|")
        cells = [cell.strip() for cell in separator.split("|")]
        return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells)

    @staticmethod
    def _table_cells(line: str) -> list[str]:
        """拆分 Markdown 表格单元格。"""
        return [cell.strip() for cell in str(line).strip().strip("|").split("|")]

    @staticmethod
    def _plain_text(text: str) -> str:
        """仅移除 Markdown 展示符号，不删除或概括回答内容。"""
        value = str(text or "")
        value = re.sub(r"!\[([^]]*)]\([^)]*\)", r"\1", value)
        value = re.sub(r"\[([^]]+)]\([^)]*\)", r"\1", value)
        value = re.sub(r"(`{1,3}|\*\*|__|~~)", "", value)
        return value.strip()

    @staticmethod
    def _notify(callback, percent: int, message: str) -> None:
        """把本地排版进度交给统一入口，回调异常不影响文件生成。"""
        if not callable(callback):
            return
        try:
            callback(percent, message)
        except Exception:
            return