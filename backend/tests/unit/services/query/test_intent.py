"""查询意图与结构化条件测试。"""

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.query.intent import has_explicit_similar_semantics, parse_query_intent
from app.services.query.models import QueryFilters


class TestQueryIntent(unittest.TestCase):
    """自然语言问题应稳定映射为可执行过滤条件和检索路由。"""

    def test_extracts_disaster_region_year_and_metric(self):
        """灾种、区域、年份与指标应同时抽取。"""
        intent = parse_query_intent("2025年7月晋北暴雨过程的极大风速是多少？")

        self.assertEqual(intent.filters.disasters, ("暴雨",))
        self.assertEqual(intent.filters.regions, ("晋北",))
        self.assertEqual(intent.filters.year, 2025)
        self.assertEqual(intent.filters.metric_codes, ("wind_gust_max_speed",))

    def test_detects_similar_case_route(self):
        """相似个例问题应进入个例画像检索。"""
        intent = parse_query_intent("找几个和2025年7月北部暴雨相似的个例")

        self.assertEqual(intent.route, "similar_cases")
        self.assertIn("暴雨", intent.filters.disasters)
        self.assertIn("北部", intent.filters.regions)

    def test_explicit_filters_merge_with_text_inference(self):
        """API 显式条件与文本推断合并：显式优先、文本补缺。"""
        filters = QueryFilters(
            disasters=("高温",),
            regions=("太原",),
            start_date=date(2025, 7, 1),
            end_date=date(2025, 7, 31),
        )

        intent = parse_query_intent("2024年晋北暴雨", explicit_filters=filters)

        self.assertEqual(intent.filters.disasters, ("高温",))
        self.assertEqual(intent.filters.regions, ("太原",))
        self.assertEqual(intent.filters.year, 2024)
        self.assertEqual(intent.filters.start_date, date(2025, 7, 1))
        self.assertEqual(intent.filters.end_date, date(2025, 7, 31))

    def test_month_day_without_year_uses_knowledge_base_neutral_window(self):
        """无年份日期不能误用当前年份，应保留 MMDD 条件。"""
        intent = parse_query_intent("7月23-26日晋北暴雨的极大风速")

        self.assertIsNone(intent.filters.start_date)
        self.assertIsNone(intent.filters.end_date)
        self.assertEqual(intent.filters.start_month_day, 723)
        self.assertEqual(intent.filters.end_month_day, 726)

    def test_single_day_is_supported(self):
        """单日问题应生成起止相同的月日窗口。"""
        intent = parse_query_intent("2025年5月2日雷暴大风过程")

        self.assertEqual(intent.filters.start_month_day, 502)
        self.assertEqual(intent.filters.end_month_day, 502)
        self.assertEqual(str(intent.filters.start_date), "2025-05-02")

    def test_month_day_statistics_route_uses_structured_cases(self):
        """只有月日窗口的统计问题也应进入结构化个例路由。"""
        intent = parse_query_intent("7月23日发生了什么，请统计")

        self.assertEqual(intent.route, "structured_cases")
        self.assertEqual(intent.filters.start_month_day, 723)
        self.assertEqual(intent.filters.end_month_day, 723)

    def test_detects_count_question(self):
        """“多少次/几起”类问题应标记 count_question。"""
        intent = parse_query_intent("2025年7月发生多少次灾害")
        self.assertTrue(intent.count_question)

    def test_does_not_mark_normal_question_as_count(self):
        """非计数问题不应误标记 count_question。"""
        intent = parse_query_intent("2025年7月28日山西哪个市温度最高")
        self.assertFalse(intent.count_question)

    def test_detects_station_location_level(self):
        """“哪个站”应识别为站点级地点问句。"""
        intent = parse_query_intent("2025年7月28日山西哪个站温度最高")
        self.assertTrue(intent.location_question)
        self.assertEqual(intent.location_level, "station")

    def test_detects_city_location_level(self):
        """“哪个市”应识别为市级地点问句。"""
        intent = parse_query_intent("2025年7月28日山西哪个市温度最高")
        self.assertTrue(intent.location_question)
        self.assertEqual(intent.location_level, "city")

    def test_no_location_level_for_plain_question(self):
        """无地点问句时 location_level 为空。"""
        intent = parse_query_intent("2025年7月北部暴雨最大降水量是多少？")
        self.assertFalse(intent.location_question)
        self.assertEqual(intent.location_level, "")

    def test_pure_month_window_with_year(self):
        """“2025年7月”应生成 701~731 月份窗与起止日期。"""
        intent = parse_query_intent("2025年7月山西发生了多少次灾害")

        self.assertEqual(intent.filters.start_month_day, 701)
        self.assertEqual(intent.filters.end_month_day, 731)
        self.assertEqual(intent.filters.start_date, date(2025, 7, 1))
        self.assertEqual(intent.filters.end_date, date(2025, 7, 31))

    def test_cross_month_window_without_year(self):
        """“3月到5月”无年份时保留 MMDD 窗口 301~531。"""
        intent = parse_query_intent("3月到5月山西发生了几次沙尘过程")

        self.assertIsNone(intent.filters.start_date)
        self.assertIsNone(intent.filters.end_date)
        self.assertEqual(intent.filters.start_month_day, 301)
        self.assertEqual(intent.filters.end_month_day, 531)

    def test_placeholder_filters_sanitized_and_fallback_to_text(self):
        """Swagger 占位 filters 应被清洗，缺失维度回退文本推断。"""
        filters = QueryFilters(
            disasters=("string",),
            regions=("string",),
            year=1900,
            start_date=date(2026, 11, 12),
            end_date=date(2026, 11, 12),
        )

        intent = parse_query_intent(
            "2025年7月山西发生了多少次灾害", explicit_filters=filters
        )

        self.assertEqual(intent.filters.disasters, ())
        self.assertEqual(intent.filters.regions, ("山西",))
        self.assertEqual(intent.filters.year, 2025)
        self.assertEqual(intent.filters.start_month_day, 701)
        self.assertEqual(intent.filters.end_month_day, 731)

    def test_infer_group_by_dimension(self):
        """计数问题含“哪种灾种”应推断 disaster 分组。"""
        intent = parse_query_intent("2025年5月山西哪种灾种最多")

        self.assertTrue(intent.count_question)
        self.assertEqual(intent.group_by, ("disaster",))

    def test_infer_group_by_for_multi_task_counts(self):
        """“暴雨和高温各几次”应推断 disaster 分组以输出分灾种计数。"""
        intent = parse_query_intent("2025年7月山西发生了多少次灾害，其中暴雨和高温各几次")

        self.assertTrue(intent.count_question)
        self.assertEqual(intent.group_by, ("disaster",))

    def test_comparison_extracts_second_time_window(self):
        """“跟7月…有什么不同”应提取第二时间窗并标记多目标。"""
        intent = parse_query_intent(
            "2025年1月有几次灾害，跟7月的灾害次数有什么不同"
        )

        self.assertTrue(intent.multi_target)
        self.assertEqual(intent.filters.start_date, date(2025, 1, 1))
        self.assertEqual(intent.filters.end_date, date(2025, 1, 31))
        self.assertIsNotNone(intent.comparison_filters)
        self.assertEqual(intent.comparison_filters.start_date, date(2025, 7, 1))
        self.assertEqual(intent.comparison_filters.end_date, date(2025, 7, 31))
        self.assertEqual(intent.comparison_filters.start_month_day, 701)
        self.assertEqual(intent.comparison_filters.end_month_day, 731)

    def test_comparison_difference_words(self):
        """“差别/区别”同样触发比较语义与第二时间窗。"""
        intent = parse_query_intent("2025年1月和7月的灾害次数有什么差别")

        self.assertTrue(intent.multi_target)
        self.assertIsNotNone(intent.comparison_filters)
        self.assertEqual(intent.comparison_filters.start_month_day, 701)

    def test_ge_bi_pattern_triggers_multi_target(self):
        """“跟…比”模式（如“跟7月的灾害次数比”）应触发多目标。"""
        intent = parse_query_intent("2025年1月的灾害次数跟7月的灾害次数比一比")

        self.assertTrue(intent.multi_target)
        self.assertIsNotNone(intent.comparison_filters)

    def test_plain_count_not_multi_target(self):
        """普通计数问题不应标记多目标，也不应产生比较时间窗。"""
        intent = parse_query_intent("2025年7月山西发生了多少次灾害")

        self.assertFalse(intent.multi_target)
        self.assertIsNone(intent.comparison_filters)

    def test_similar_case_not_multi_target(self):
        """相似个例问句（含“跟…相似”）不应误判为比较多目标。"""
        intent = parse_query_intent("找几个和2025年7月北部暴雨相似的个例")

        self.assertFalse(intent.multi_target)
        self.assertIsNone(intent.comparison_filters)


if __name__ == "__main__":
    unittest.main()


class TestSimilarCaseImplicitRouting(unittest.TestCase):
    """M1：隐式相似个例语义路由（实况描述 + 分析/预警，而非仅硬编码关键词）。"""

    def test_current_event_plus_analysis_warning_routes_similar(self):
        """“当前灾害实况 + 帮我分析并作出预警”应判定为相似个例路由。"""
        question = (
            "昨日夜间至今日白天，在副热带高压边缘暖湿气流与太行山前地形辐合的共同作用下，"
            "晋东南出现极端暖区暴雨。晋城、长治沿线累计降水量普遍达到120至240毫米，"
            "部分迎风坡站点突破280毫米，小时雨强维持在40至70毫米。"
            "此次过程无明显冷空气触发，主要依靠低层充沛水汽和地形强迫抬升，"
            "导致降水持续时间长、累积雨量极大。由于土壤含水量已趋于饱和，"
            "地质灾害滞后效应显著，需重点关注山区沟谷、边坡及水库下游安全，"
            "气象服务周期需适当延长 帮我分析一下并作出预警"
        )
        intent = parse_query_intent(question)
        self.assertEqual(intent.route, "similar_cases")

    def test_xiang_na_phrase_routes_similar(self):
        """“像哪几次/像历史上哪次”等口语问法应判定为相似个例路由。"""
        self.assertEqual(parse_query_intent("晋东南暖区暴雨像哪几次").route, "similar_cases")
        self.assertEqual(parse_query_intent("晋东南暖区暴雨像历史上哪次").route, "similar_cases")
        self.assertEqual(parse_query_intent("有没有类似2025-07的过程可参考").route, "similar_cases")

    def test_count_question_not_rerouted_by_warning_word(self):
        """计数类问题即使含“预警”也不应被组合规则误判为相似个例。"""
        intent = parse_query_intent("昨日高温预警发布了几次")
        self.assertEqual(intent.route, "structured_cases")

    def test_plain_historical_analysis_keeps_hybrid(self):
        """纯历史时段分析（无当前事件描述）不应被组合规则误判，留待 LLM 兜底。"""
        intent = parse_query_intent("分析一下2025年7月晋北暴雨过程")
        self.assertEqual(intent.route, "hybrid")

    def test_has_explicit_similar_semantics(self):
        """显式相似触发词应判定 True，比较类与隐式分析/预警应判定 False。"""
        self.assertTrue(has_explicit_similar_semantics("有没有类似2025-07的过程可参考"))
        self.assertTrue(has_explicit_similar_semantics("晋东南暖区暴雨像哪几次"))
        self.assertTrue(has_explicit_similar_semantics("找几个和2025年7月北部暴雨相似的个例"))
        # 比较类词（对比/比较/异同）不算显式相似请求
        self.assertFalse(has_explicit_similar_semantics("2025年1月和7月的灾害有什么差别"))
        self.assertFalse(has_explicit_similar_semantics("2025年1月和7月对比一下"))
        # 隐式"分析/预警"语义不算显式相似请求
        self.assertFalse(has_explicit_similar_semantics("帮我分析一下2025年7月28日强对流天气过程"))
        self.assertFalse(has_explicit_similar_semantics("昨日晋东南出现极端暖区暴雨，帮我分析一下并作出预警"))
    def test_date_anchor_kb_analysis_not_similar(self):
        """P2 修复：跨轮指代库内已知过程（含日期锚点、无即时词）不应判为相似个例。

        说明："帮我分析一下1月3号这个灾害的实况信息"指的是上一轮列出的
        "1-3 日雨雪天气过程"（库内个例），规则层不应再命中组合规则误判。
        """
        intent = parse_query_intent(
            "帮我分析一下1月3号这个灾害的实况信息，以及相应的数据指标"
        )
        self.assertNotEqual(intent.route, "similar_cases")

    def test_date_anchor_with_year_kb_analysis_not_similar(self):
        """P2 修复：带完整年份日期的库内过程分析同样不判相似。"""
        intent = parse_query_intent("分析一下2025年3月1日这个灾害的实况信息")
        self.assertNotEqual(intent.route, "similar_cases")

    def test_immediacy_with_date_anchor_still_similar(self):
        """P2 修复：带即时词（昨日/出现了）的当前实况描述即使含日期仍判相似。

        说明：P2 只收紧"无即时词 + 日期锚点"的库内指代场景，
        真正的当前灾害描述（昨日/夜间/出现了）不受影响。
        """
        intent = parse_query_intent(
            "昨日3月1日出现了暴雨，帮我分析一下并作出预警"
        )
        self.assertEqual(intent.route, "similar_cases")
