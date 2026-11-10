"""PDF 文本解析单元测试。"""

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain import (
    extract_date_range,
    extract_disaster_types,
    infer_report_month,
    parse_pdf_text,
    split_processes,
)


class TestDateRange(unittest.TestCase):
    """日期解析测试。"""

    def test_date_range_same_month(self):
        """同月日期范围：1 月 23-26 日。"""
        self.assertEqual(
            extract_date_range("1 月 23-26日雨雪寒潮大风天气过程", 2025),
            (date(2025, 1, 23), date(2025, 1, 26)),
        )

    def test_date_range_single_day(self):
        """单日过程：1 月 11 日。"""
        self.assertEqual(
            extract_date_range("1 月 11日降雪天气过程", 2025),
            (date(2025, 1, 11), date(2025, 1, 11)),
        )

    def test_date_range_default_month(self):
        """标题无月份时用报告月份兜底：14-15 日（3 月）。"""
        self.assertEqual(
            extract_date_range("14-15 日暴雪天气过程", 2025, default_month=3),
            (date(2025, 3, 14), date(2025, 3, 15)),
        )

    def test_date_range_avoid_time_noise(self):
        """日期范围不应被"08:00 至 17 日"中的 00 干扰。"""
        self.assertEqual(
            extract_date_range("1 月 14日-15日寒潮天气过程", 2025),
            (date(2025, 1, 14), date(2025, 1, 15)),
        )

    def test_infer_report_month(self):
        """报告月份推断：FST2025-3 → 3，2025年1月 → 1。"""
        self.assertEqual(infer_report_month("FST2025-3.pdf"), 3)
        self.assertEqual(infer_report_month("山西省2025年1月天气过程总结.pdf"), 1)
        self.assertIsNone(infer_report_month(""))


class TestDisasterExtraction(unittest.TestCase):
    """灾种抽取测试。"""

    def test_primary_from_title(self):
        """主灾种取标题第一个标准灾种：雨雪寒潮大风 → 雨雪。"""
        primary, types = extract_disaster_types("1 月 23-26日雨雪寒潮大风天气过程")
        self.assertEqual(primary, "雨雪")
        self.assertIn("寒潮", types)
        self.assertIn("大风", types)

    def test_no_duplicate_substring(self):
        """短时强降水不应因包含强降水子串而重复命中。"""
        _primary, types = extract_disaster_types(
            "5 月 8~9日强对流天气过程", "出现短时强降水天气"
        )
        self.assertEqual(types.count("短时强降水"), 1)
        self.assertEqual(types.count("强降水"), 0)


class TestProcessSplitting(unittest.TestCase):
    """过程切分测试。"""

    def test_split_processes_filters_report_sections(self):
        """切分应过滤"预报服务情况"等非过程章节。"""
        text = (
            "一、1 月 11日降雪天气过程\n正文内容\n"
            "二、1 月 14日-15日寒潮天气过程\n正文内容\n"
            "三、预报服务情况\n预警列表\n"
        )
        titles = [title for title, _body in split_processes(text)]
        self.assertEqual(len(titles), 2)
        self.assertNotIn("预报服务情况", titles)

    def test_parse_pdf_text_basic(self):
        """整份文本解析应产出个例并带日期。"""
        text = (
            "一、1 月 23-26日雨雪寒潮大风天气过程\n"
            "全省出现雨雪天气，降水量介于0.1～23.5毫米之间。\n"
            "二、预报服务情况\n预警列表\n"
        )
        cases = parse_pdf_text(text, source_pdf="FST2025-1.pdf")
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].case.start_date, date(2025, 1, 23))

    def test_metrics_and_disasters_ignore_summary_and_forecast_sections(self):
        """小结与预报检验中的数字/灾种不应混入个例实况。"""
        text = (
            "一、1 月 11日降雪天气过程\n"
            "1.天气实况\n全省出现降雪天气。\n"
            "2.预报偏差分析\n模式预报TS评分显示降水量10-15mm。\n"
            "3.小结\n影响山西的天气为寒潮、大风、降雪和雾霾，"
            "全省降水量介于0.1～23.5毫米之间。\n"
            "二、预报服务情况\n预警列表\n"
        )

        cases = parse_pdf_text(text, source_pdf="FST2025-1.pdf")

        self.assertEqual(len(cases), 1)
        disasters = {item.disaster_name for item in cases[0].disasters}
        self.assertEqual(disasters, {"降雪"})
        metric_codes = {item.metric_code for item in cases[0].metrics}
        self.assertNotIn("precipitation_total_range", metric_codes)


if __name__ == "__main__":
    unittest.main()
