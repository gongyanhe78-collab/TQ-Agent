"""P4 报告导出单元测试：标题提取与 Markdown 转 PDF（reportlab 纯 Python 后端）。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.report_export.conversation_report import ConversationReportBuilder
from app.services.report_export.report_html import _inline_html, _parse_markdown
from app.services.report_export.report_pdf import _inline_to_rl
from app.services.report_export.report_title import report_title

SAMPLE_ANSWER = """## 2025年7月山西暴雨过程分析

7月山西共发生 **6 次**灾害过程，以暴雨、强降水为主。

| 月份 | 次数 |
| --- | --- |
| 1月 | 3 |
| 7月 | 6 |

1. 7月2-3日分散性暴雨；
2. 7月23-26日北部极端暴雨。

> 结论：7月灾害次数是1月的 2 倍。
"""


class TestReportTitle(unittest.TestCase):
    """标题提取规则。"""

    def test_year_month_range(self) -> None:
        """年份+多月份生成区间标题。"""
        title = report_title("2025年1月到3月山西有几次灾害？", "回答")
        self.assertEqual(title, "2025年1月至3月气象灾害分析报告")

    def test_year_single_month(self) -> None:
        """年份+单月份生成单月标题。"""
        title = report_title("2025年7月山西有多少次灾害？", "回答")
        self.assertEqual(title, "2025年7月气象灾害分析报告")

    def test_year_only(self) -> None:
        """仅年份生成年度标题。"""
        title = report_title("2025年山西大风分布？", "回答")
        self.assertEqual(title, "2025年气象灾害分析报告")

    def test_fallback_from_answer_heading(self) -> None:
        """无年份时回退到回答首标题。"""
        title = report_title("分析一下暴雨过程", "## 极端暴雨过程分析")
        self.assertTrue(title.endswith("报告"))

    def test_fallback_from_question(self) -> None:
        """无年份无标题时压缩问题文本。"""
        title = report_title("帮我分析一下", "")
        self.assertTrue(title.endswith("报告"))


class TestConversationReportBuilder(unittest.TestCase):
    """PDF 生成：强制使用 reportlab 后端（禁用浏览器探测）。"""

    def test_build_reportlab_pdf(self) -> None:
        """包含标题/表格/列表的回答能生成有效 PDF。"""
        builder = ConversationReportBuilder()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.pdf"
            result = builder.build(
                SAMPLE_ANSWER,
                output,
                "2025年7月气象灾害分析报告",
            )
            self.assertTrue(result.is_file())
            self.assertGreater(result.stat().st_size, 500)
            # PDF 头与基本结构校验。
            header = output.read_bytes()[:5]
            self.assertEqual(header, b"%PDF-")

    def test_empty_answer_rejected(self) -> None:
        """空回答抛出 ValueError。"""
        builder = ConversationReportBuilder()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                builder.build("", Path(tmp) / "empty.pdf", "空报告")

    def test_parse_markdown_blocks(self) -> None:
        """解析出标题/表格/列表/引用块，保持顺序。"""
        blocks = _parse_markdown(SAMPLE_ANSWER)
        types = [block["type"] for block in blocks]
        self.assertIn("heading", types)
        self.assertIn("table", types)
        self.assertIn("list", types)
        self.assertIn("paragraph", types)
        table = next(block for block in blocks if block["type"] == "table")
        self.assertEqual(table["headers"], ["月份", "次数"])
        self.assertEqual(len(table["rows"]), 2)

    def test_inline_to_rl_underscore_not_italic(self) -> None:
        """粗体内含下划线的术语不再生成交叉嵌套标签（A-1 根治）。"""
        result = _inline_to_rl(
            "晴雨预报以 **CMA_GD** 最优；全球模式中 **ECMWF 优于 CMA_GFS**；"
        )
        self.assertIn("<b>CMA_GD</b>", result)
        self.assertIn("<b>ECMWF 优于 CMA_GFS</b>", result)
        self.assertNotIn("<i>", result)
        # reportlab 必须能解析该片段，不再抛 Parse error。
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.platypus import Paragraph

        pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
        style = ParagraphStyle(
            "test", fontName="STSong-Light", fontSize=10.5, leading=16.5
        )
        Paragraph(result, style)  # 不抛异常即通过

    def test_inline_html_underscore_not_italic(self) -> None:
        """浏览器后端的 HTML 版同样不把下划线当斜体。"""
        result = _inline_html(
            "**CMA_GD** 与 **CMA_GFS** 对比"
        )
        self.assertIn("<strong>CMA_GD</strong>", result)
        self.assertIn("<strong>CMA_GFS</strong>", result)
        self.assertNotIn("<em>", result)

    def test_build_reportlab_pdf_with_underscore(self) -> None:
        """含下划线术语的完整回答能生成有效 PDF（原复现场景）。"""
        content = (
            "## 数值模式检验\n\n"
            "- 晴雨预报以 **CMA_GD** 最优；全球模式中 **ECMWF 优于 CMA_GFS**；\n"
            "- **CMA_GFS 在 1 mm 以上量级降水明显优于前者**；\n\n"
            "| 模式 | 结论 |\n| --- | --- |\n| CMA_GD | 最优 |\n| CMA_GFS | 次优 |"
        )
        builder = ConversationReportBuilder()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "underscore.pdf"
            result = builder.build(content, output, "数值模式检验报告")
            self.assertTrue(result.is_file())
            self.assertGreater(result.stat().st_size, 500)
            self.assertEqual(output.read_bytes()[:5], b"%PDF-")

    def test_build_reportlab_malformed_fallback(self) -> None:
        """畸形标签内容触发段落降级，导出仍不中断（B-1 兜底）。"""
        content = (
            "## 说明\n\n"
            "回答中出现了未闭合的字面标签：<b> 未闭合示例\n\n"
            "以及带属性的 img：<img src=x> 示例\n\n"
            "结论：PDF 仍然生成。"
        )
        builder = ConversationReportBuilder()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "malformed.pdf"
            result = builder.build(content, output, "畸形内容兜底报告")
            self.assertTrue(result.is_file())
            self.assertGreater(result.stat().st_size, 500)
            self.assertEqual(output.read_bytes()[:5], b"%PDF-")
