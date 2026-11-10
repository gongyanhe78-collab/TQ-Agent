"""个例文本切分单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain import CaseRecord, ParsedCase, build_text_chunks, parse_pdf_text


CASE_TITLE = "7月28日强对流天气过程"


class TestChunkTitleAndType(unittest.TestCase):
    """切分块应带层级标题、个例定位与正确的小节类型。"""

    def test_title_combines_case_and_section(self):
        """标题格式为“过程标题 -> 小节标题”，并携带个例定位。"""
        body = (
            "1.天气实况\n"
            "7月28日14时至29日05时，全省出现雷暴大风天气。\n"
            "2.环流形势演变特征\n"
            "受低空切变线影响，全省出现强降水。\n"
            "3.预报及服务难点\n"
            "预报员提前发布预警。\n"
        )
        case = CaseRecord(
            title=CASE_TITLE,
            case_id="case-001",
            case_code="2025-07-05",
        )

        chunks = build_text_chunks(ParsedCase(case=case, full_text=body))

        self.assertEqual(
            [chunk.title for chunk in chunks],
            [
                f"{CASE_TITLE} -> 天气实况",
                f"{CASE_TITLE} -> 环流形势演变特征",
                f"{CASE_TITLE} -> 预报及服务难点",
            ],
        )
        self.assertEqual(
            [chunk.chunk_type for chunk in chunks],
            ["weather_facts", "circulation", "forecast"],
        )
        self.assertTrue(all(chunk.case_id == "case-001" for chunk in chunks))
        self.assertTrue(all(chunk.case_code == "2025-07-05" for chunk in chunks))
        self.assertEqual([chunk.seq for chunk in chunks], [1, 1, 1])
        self.assertEqual(
            chunks[0].content,
            "7月28日14时至29日05时，全省出现雷暴大风天气。",
        )

    def test_without_section_uses_case_title(self):
        """没有小节标题时，块标题只保留过程标题。"""
        case = CaseRecord(title=CASE_TITLE)
        parsed = ParsedCase(
            case=case,
            full_text="全省出现分布不均的雷雨和雷暴大风天气。",
        )

        chunks = build_text_chunks(parsed)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].title, CASE_TITLE)
        self.assertEqual(chunks[0].chunk_type, "weather_facts")
        self.assertEqual(chunks[0].seq, 1)

    def test_section_heading_variants_are_recognized(self):
        """不同编号样式的小节标题都应被识别并映射到对应类型。"""
        body = (
            "1、过程特征及实况\n甲。\n"
            "2 环流形势演变及天气成因分析\n乙。\n"
            "3、流型配置及强降水落区\n丙。\n"
            "4、预报偏差分析\n丁。\n"
            "5、小结\n戊。\n"
        )

        chunks = build_text_chunks(
            ParsedCase(case=CaseRecord(title=CASE_TITLE), full_text=body)
        )

        self.assertEqual(
            [chunk.chunk_type for chunk in chunks],
            [
                "weather_facts",
                "circulation",
                "circulation",
                "forecast",
                "summary",
            ],
        )
        self.assertEqual(
            [chunk.title for chunk in chunks],
            [
                f"{CASE_TITLE} -> 过程特征及实况",
                f"{CASE_TITLE} -> 环流形势演变及天气成因分析",
                f"{CASE_TITLE} -> 流型配置及强降水落区",
                f"{CASE_TITLE} -> 预报偏差分析",
                f"{CASE_TITLE} -> 小结",
            ],
        )
        self.assertTrue(all("1、过程特征及实况" not in chunk.content for chunk in chunks))

    def test_body_line_starting_with_section_keyword_is_not_heading(self):
        """正文行以“影响系统”开头但带说明文字时，不得被误判为小节标题。"""
        body = (
            "1.天气实况\n"
            "甲。\n"
            "影响系统 高空槽、副高、低空切变线\n"
            "乙。\n"
        )

        chunks = build_text_chunks(
            ParsedCase(case=CaseRecord(title=CASE_TITLE), full_text=body)
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_type, "weather_facts")
        self.assertIn("影响系统 高空槽、副高、低空切变线", chunks[0].content)

    def test_circulation_form_and_model_verification_headings(self):
        """“环流形式”应归为环流，“模式检验”应归为预报。"""
        body = (
            "1.天气实况\n甲。\n"
            "2.环流形式演变及特征\n乙。\n"
            "3.模式检验\n丙。\n"
            "4.小结\n丁。\n"
        )

        chunks = build_text_chunks(
            ParsedCase(case=CaseRecord(title=CASE_TITLE), full_text=body)
        )

        self.assertEqual(
            [chunk.chunk_type for chunk in chunks],
            ["weather_facts", "circulation", "forecast", "summary"],
        )


class TestChunkSplitting(unittest.TestCase):
    """长文应按上限切分，并在相邻块之间重叠一句。"""

    def test_long_section_splits_with_overlap(self):
        """单块不超过 600 字，相邻块共享上一块的最后一句。"""
        sentence_a = "甲" * 280 + "。"
        sentence_b = "乙" * 280 + "。"
        sentence_c = "丙" * 280 + "。"
        body = "1.天气实况\n" + sentence_a + sentence_b + sentence_c

        chunks = build_text_chunks(
            ParsedCase(case=CaseRecord(title=CASE_TITLE), full_text=body)
        )

        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(chunk.char_count <= 600 for chunk in chunks))
        self.assertEqual([chunk.seq for chunk in chunks], [1, 2])
        self.assertIn(sentence_b, chunks[0].content)
        self.assertIn(sentence_b, chunks[1].content)


class TestChunkCaseIsolation(unittest.TestCase):
    """切分不得跨个例，月度总结不得混入个例块。"""

    def test_parse_pdf_text_builds_chunks_per_case(self):
        """整份 PDF 解析后，每个个例只包含自己的文本块。"""
        text = (
            "一、1 月 11日降雪天气过程\n"
            "1.天气实况\n甲。\n"
            "二、1 月 14日-15日寒潮天气过程\n"
            "1.天气实况\n乙。\n"
        )

        cases = parse_pdf_text(text, source_pdf="FST2025-1.pdf")

        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[0].chunks[0].content, "甲。")
        self.assertEqual(cases[1].chunks[0].content, "乙。")
        self.assertEqual(
            cases[0].chunks[0].title,
            "1 月 11日降雪天气过程 -> 天气实况",
        )
        self.assertEqual(
            cases[1].chunks[0].title,
            "1 月 14日-15日寒潮天气过程 -> 天气实况",
        )

    def test_monthly_summary_is_not_a_case_chunk(self):
        """PDF 开头的月度总结不是个例，不得进入个例块列表。"""
        text = (
            "一、天气气候概况\n"
            "1 月全省平均气温较常年偏高。\n"
            "二、1 月 11日降雪天气过程\n"
            "1.天气实况\n"
            "全省出现降雪天气。\n"
        )

        cases = parse_pdf_text(text, source_pdf="FST2025-1.pdf")
        titles = [chunk.title for case in cases for chunk in case.chunks]

        self.assertEqual(len(cases), 1)
        self.assertEqual(titles, ["1 月 11日降雪天气过程 -> 天气实况"])


if __name__ == "__main__":
    unittest.main()
