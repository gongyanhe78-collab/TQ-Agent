"""预警解析与三阶段关联单元测试。"""

import sys
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain.models import CaseWarning, Warning
from app.domain.warnings import (
    associate_warnings_to_cases,
    compute_warning_phase,
    dedupe_case_warnings,
    parse_pdf_warnings,
    parse_warning_table,
    split_warning_parts,
    warning_disaster_matches,
    warning_region_matches,
)


class TestTableParsing(unittest.TestCase):
    """三列预警表格规则解析。"""

    def test_parse_march_format(self):
        """3 月格式：日期/时间/类型/等级/状态/区域/正文。"""
        body = (
            "时间 种类 内容\n"
            "03 月 01 日\n10 时 41 分 寒潮蓝色预警 \n"
            "预警区域：忻州东部、太原中东部。\n"
            "预计未来 48 小时预警区域最低气温将要下降 8℃以上。\n"
            "03 月 02 日\n11 时 02 分\n道路结冰黄色预警（变更）\n"
            "预警区域：大同、朔州。\n"
            "预计预警区域未来 24 小时可能出现对交通有影响的道路结冰。\n"
        )
        warnings = parse_warning_table(body, report_month=3, year=2025)
        self.assertEqual(len(warnings), 2)
        first = warnings[0]
        self.assertEqual(first.warning_type, "寒潮")
        self.assertEqual(first.level, "蓝色")
        self.assertEqual(first.issue_time, datetime(2025, 3, 1, 10, 41))
        self.assertIn("忻州东部", first.area_text)
        self.assertTrue(first.content.startswith("预计未来48小时"))
        second = warnings[1]
        self.assertEqual(second.variant, "变更")
        self.assertEqual(second.issue_time, datetime(2025, 3, 2, 11, 2))

    def test_parse_january_split_time(self):
        """1 月格式：时间跨行（"1月04日9" + "时59分"）。"""
        body = (
            "时间 种类 内容\n"
            "1月04日9\n时59分 大风蓝色预警\n"
            "预警区域：大同市、朔州市。\n"
        )
        warnings = parse_warning_table(body, report_month=1, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].issue_time, datetime(2025, 1, 4, 9, 59))

    def test_parse_february_day_only(self):
        """2 月格式：无月字段（报告月兜底）。"""
        body = (
            "时 间 种 类 内 容\n"
            "2日 16时 30分 寒潮蓝色预警 预警区域：大同市。\n"
        )
        warnings = parse_warning_table(body, report_month=2, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].issue_time, datetime(2025, 2, 2, 16, 30))

    def test_parse_june_spaced_and_colon(self):
        """6 月格式：冒号时间 + 拆字类型。"""
        body = (
            "时 间 种 类 内 容\n"
            "6 月 2 日 \n10:38 \n大 风 蓝 色\n预警 \n"
            "预警区域：全省大部分地区。预计今天白天预警区域可能受大风影响。\n"
        )
        warnings = parse_warning_table(body, report_month=6, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].warning_type, "大风")
        self.assertEqual(warnings[0].level, "蓝色")
        self.assertEqual(warnings[0].issue_time, datetime(2025, 6, 2, 10, 38))

    def test_parse_april_year_prefix(self):
        """4 月格式：日期带年份前缀。"""
        body = (
            "时间 种类 内容\n"
            "2025年 04月 01日\n09时 47分 大风蓝色预警\n"
            "预警区域：全省大部分地区。\n"
        )
        warnings = parse_warning_table(body, report_month=4, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].issue_time, datetime(2025, 4, 1, 9, 47))

    def test_ignore_important_info(self):
        """"重要气象信息"不应被当作预警。"""
        body = (
            "时间 种类 内容\n"
            "1月20 日 重要气象信息 受冷空气影响，预计 1 月 24-26 日我省将出现雨雪天气。\n"
        )
        warnings = parse_warning_table(body, report_month=1, year=2025)
        self.assertEqual(warnings, [])

    def test_narrative_without_header_not_parsed(self):
        """无"时间 种类 内容"表头的叙述式文本不应被当作表格解析。"""
        body = "针对此次降水过程，共发布暴雨蓝色预警5期、暴雨黄色预警2期。"
        warnings = parse_warning_table(body, report_month=7, year=2025)
        self.assertEqual(warnings, [])

    def test_content_line_with_date_not_new_entry(self):
        """正文中出现的日期（如"预计5月3日早晨"）不应新起条目。"""
        body = (
            "时间 种类 内容\n"
            "05 月02 日 10 时 10 分 大风蓝色预警\n"
            "预警区域：全省。\n"
            "预计 5 月3 日早晨预警区域最低气温将要下降到 0℃以下。\n"
        )
        warnings = parse_warning_table(body, report_month=5, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertIn("5月3日", warnings[0].content)

    def test_parse_strips_page_marker(self):
        """跨页表格条目中的"===== 第N页 ====="标记应从区域/正文字段剔除。"""
        body = (
            "时间 种类 内容\n"
            "03 月 14 日 15 时 10 分 暴雪黄色预警\n"
            "预警区域：大同、朔州东部、忻州西部和东部、吕梁北部===== 第13页 =====15 时 10 分发布暴雪黄色预警\n"
            "预计未来 24 小时预警区域降雪量将达 10 毫米以上。\n"
        )
        warnings = parse_warning_table(body, report_month=3, year=2025)
        self.assertEqual(len(warnings), 1)
        self.assertNotIn("=====", warnings[0].area_text)
        self.assertNotIn("=====", warnings[0].content)
        self.assertIn("大同、朔州东部", warnings[0].area_text)
        self.assertEqual(warnings[0].issue_time, datetime(2025, 3, 14, 15, 10))


class TestSectionLocating(unittest.TestCase):
    """预警章节定位（一级章节 / 过程正文尾部）。"""

    def test_split_warning_parts_level1_section(self):
        """一级章节（3 月"四、3 月预报服务情况"）应被定位。"""
        text = (
            "一、14-15 日暴雪天气过程\n正文\n"
            "四、3 月预报服务情况\n时间 种类 内容\n"
            "03 月 14 日 15 时 10 分 暴雪黄色预警\n预警区域：大同市。\n"
        )
        parts = split_warning_parts(text)
        self.assertEqual(len(parts), 1)
        title, start, end, body = parts[0]
        self.assertIn("3 月预报服务情况", title)
        self.assertIsNone(start)

    def test_split_warning_parts_process_tail(self):
        """过程正文尾部（1 月"预报服务情况"）应被定位并带过程日期。"""
        text = (
            "一、1 月 23-26日雨雪寒潮大风天气过程\n正文内容\n"
            "预报服务情况\n时间 种类 内容\n"
            "1月24日11时23分 寒潮蓝色预警\n预警区域：全省。\n"
        )
        parts = split_warning_parts(text)
        self.assertEqual(len(parts), 1)
        _title, start, end, body = parts[0]
        self.assertEqual(start, date(2025, 1, 23))
        self.assertEqual(end, date(2025, 1, 26))

    def test_parse_pdf_warnings_integration(self):
        """整份文本解析应产出章节与预警。"""
        text = (
            "一、3 月 14-15 日暴雪天气过程\n受冷空气影响出现雨雪天气。\n"
            "四、3 月预报服务情况\n时间 种类 内容\n"
            "03 月 14 日 15 时 10 分 暴雪黄色预警\n预警区域：大同、朔州东部。\n"
            "03 月 15 日 10 时 25 分 道路结冰黄色预警（变更）\n预警区域：忻州市。\n"
        )
        sections = parse_pdf_warnings(text, source_pdf="FST2025-3.pdf")
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].format, "table")
        self.assertEqual(len(sections[0].warnings), 2)
        self.assertEqual(sections[0].warnings[0].warning_type, "暴雪")
        self.assertEqual(sections[0].warnings[0].issue_time, datetime(2025, 3, 14, 15, 10))


class TestPhase(unittest.TestCase):
    """三阶段划分边界。"""

    def test_prior(self):
        """过程开始前 1~3 天为灾前；第 4 天起不关联。"""
        start, end = date(2025, 3, 14), date(2025, 3, 15)
        self.assertEqual(compute_warning_phase(date(2025, 3, 13), start, end), "prior")
        self.assertEqual(compute_warning_phase(date(2025, 3, 11), start, end), "prior")
        self.assertIsNone(compute_warning_phase(date(2025, 3, 10), start, end))

    def test_during(self):
        """过程当天开始及过程期间为灾中。"""
        start, end = date(2025, 3, 14), date(2025, 3, 15)
        self.assertEqual(compute_warning_phase(date(2025, 3, 14), start, end), "during")
        self.assertEqual(compute_warning_phase(date(2025, 3, 15), start, end), "during")

    def test_post(self):
        """过程结束后 1~3 天为灾后；第 4 天起不关联。"""
        start, end = date(2025, 3, 14), date(2025, 3, 15)
        self.assertEqual(compute_warning_phase(date(2025, 3, 16), start, end), "post")
        self.assertEqual(compute_warning_phase(date(2025, 3, 18), start, end), "post")
        self.assertIsNone(compute_warning_phase(date(2025, 3, 19), start, end))

    def test_monthly_when_no_date(self):
        """无发布日期或过程日期时返回 None（不关联）。"""
        self.assertIsNone(compute_warning_phase(None, date(2025, 3, 14), date(2025, 3, 15)))
        self.assertIsNone(compute_warning_phase(date(2025, 3, 14), None, None))


class TestAssociation(unittest.TestCase):
    """关联置信度与窗口过滤。"""

    def _warning(self, day: int) -> Warning:
        return Warning(
            warning_type="暴雪",
            level="黄色",
            issue_time=datetime(2025, 3, day, 10, 0),
            area_text="大同、朔州东部",
        )

    def _case(self, **overrides) -> dict:
        case = {
            "case_id": "c1",
            "start_date": date(2025, 3, 14),
            "end_date": date(2025, 3, 15),
            "disasters": ["暴雪", "雨雪"],
            "regions": ["大同"],
        }
        case.update(overrides)
        return case

    def test_window_link_with_confidence(self):
        """窗口内预警按灾种+区域组合置信度关联。"""
        warnings = [self._warning(13), self._warning(14), self._warning(16), self._warning(10)]
        cases = [self._case()]
        links = associate_warnings_to_cases(warnings, cases)
        phases = sorted(link.phase for link in links)
        self.assertEqual(phases, ["during", "post", "prior"])
        # 4 天前（03-10）超出前窗不关联。
        self.assertEqual(len(links), 3)
        for link in links:
            self.assertEqual(link.confidence, 0.90)
            self.assertEqual(link.case_id, "c1")

    def test_family_only_lower_confidence(self):
        """灾种同族但区域不命中时置信度 0.75。"""
        warnings = [self._warning(14)]
        warnings[0].area_text = "临汾、运城"
        cases = [self._case()]
        links = associate_warnings_to_cases(warnings, cases)
        self.assertEqual(links[0].confidence, 0.75)

    def test_unrelated_disaster_weak_confidence(self):
        """灾种不相关（如大风预警挂到暴雪过程）置信度 0.50。"""
        warnings = [self._warning(14)]
        warnings[0].warning_type = "大风"
        cases = [self._case(disasters=["暴雪"])]
        links = associate_warnings_to_cases(warnings, cases)
        self.assertEqual(links[0].confidence, 0.50)

    def test_out_of_window_not_linked(self):
        """超窗预警（过程前 10 天）不关联。"""
        warnings = [self._warning(4)]
        links = associate_warnings_to_cases(warnings, [self._case()])
        self.assertEqual(links, [])

    def test_dedupe_keeps_highest_confidence(self):
        """去重保留置信度最高的一条。"""
        links = [
            CaseWarning(case_id="c1", warning_type="暴雪", level="黄色",
                        issue_time=datetime(2025, 3, 14, 10, 0), phase="during", confidence=0.75),
            CaseWarning(case_id="c1", warning_type="暴雪", level="黄色",
                        issue_time=datetime(2025, 3, 14, 10, 0), phase="during", confidence=0.90),
        ]
        result = dedupe_case_warnings(links)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].confidence, 0.90)


class TestMatchHelpers(unittest.TestCase):
    """灾种/区域匹配辅助。"""

    def test_disaster_family(self):
        """暴雪与雨雪/降雪同族；与高温不同族。"""
        self.assertTrue(warning_disaster_matches("暴雪", ["雨雪"]))
        self.assertTrue(warning_disaster_matches("暴雪", ["降雪"]))
        self.assertFalse(warning_disaster_matches("暴雪", ["高温"]))

    def test_region_match(self):
        """区域命中与全省命中。"""
        self.assertTrue(warning_region_matches("大同、朔州东部", ["大同"]))
        self.assertTrue(warning_region_matches("全省大部分地区", ["临汾"]))
        self.assertFalse(warning_region_matches("临汾、运城", ["大同"]))


if __name__ == "__main__":
    unittest.main()