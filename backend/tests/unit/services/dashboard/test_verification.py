"""预警反馈判定引擎单元测试（纯逻辑，不依赖数据库）。

覆盖口径（业务已确认）：
    1. 生效窗口 = 发布日 + 次日；
    2. 同日同灾种多发合并取最高等级，跨天变更/升级按最新一条续算窗口；
    3. 区域粒度：预警区域出现城市名即算覆盖该市（"朔州东北部"=朔州）；
    4. 漏报按过程级（有实况但无预警的过程数）。
"""

import sys
import unittest
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.domain.models import Warning
from app.domain.region_parse import expand_case_cities, parse_warning_cities
from app.services.dashboard.verification import (
    build_actuals,
    build_effective_warnings,
    detail_verification,
    effective_days,
    has_covering_warning,
    heatmap_verification,
    monthly_verification,
    verify_warning,
)


def _warning(
    day: int,
    warning_type: str = "暴雪",
    level: str = "黄色",
    variant: str | None = None,
    area_text: str = "大同市",
) -> Warning:
    """构造测试预警。"""
    return Warning(
        warning_type=warning_type,
        level=level,
        issue_time=datetime(2025, 3, day, 10, 0),
        variant=variant,
        area_text=area_text,
        source_pdf="FST2025-3.pdf",
        month_report="2025-03",
        is_attached=False,
    )


def _case(
    start: str,
    end: str,
    title: str,
    disasters: list[str],
    regions: list[str],
    case_id: str = "case-1",
) -> dict:
    """构造测试过程字典。"""
    return {
        "case_id": case_id,
        "title": title,
        "start_date": date.fromisoformat(start),
        "end_date": date.fromisoformat(end),
        "disasters": disasters,
        "regions": regions,
    }


class TestParseWarningCities(unittest.TestCase):
    """预警区域解析。"""

    def test_province_alias(self):
        """"全省"覆盖全部 11 市。"""
        self.assertEqual(len(parse_warning_cities("全省大部分地区。")), 11)

    def test_area_alias(self):
        """"晋北"展开为大同/朔州/忻州。"""
        self.assertEqual(
            parse_warning_cities("晋北地区"),
            {"大同", "朔州", "忻州"},
        )

    def test_city_with_direction(self):
        """"朔州东北部"算覆盖朔州全市（城市名优先于方位词）。"""
        self.assertEqual(parse_warning_cities("朔州东北部"), {"朔州"})

    def test_multi_segments(self):
        """多片段原文：大同市、朔州东北部、太原市北部。"""
        self.assertEqual(
            parse_warning_cities("大同市、朔州东北部、太原市北部"),
            {"大同", "朔州", "太原"},
        )

    def test_mixed_area_and_city(self):
        """"晋北、山西中部"同时展开区域，不误判"山西"为全省。"""
        self.assertEqual(
            parse_warning_cities("晋北、山西中部"),
            {"大同", "朔州", "忻州", "太原", "阳泉", "晋中", "吕梁"},
        )

    def test_expand_case_cities(self):
        """过程区域展开：山西=11市、晋北=3市。"""
        self.assertEqual(len(expand_case_cities(["山西"])), 11)
        self.assertEqual(
            expand_case_cities(["晋北", "太原"]),
            {"大同", "朔州", "忻州", "太原"},
        )


class TestEffectiveDays(unittest.TestCase):
    """生效窗口规则。"""

    def test_normal_window(self):
        """常规预警生效窗口 = 发布日 + 次日。"""
        days = effective_days(_warning(14))
        self.assertEqual(days, [date(2025, 3, 14), date(2025, 3, 15)])

    def test_dismiss_window_empty(self):
        """"解除"类预警生效窗口为空（不再预报）。"""
        days = effective_days(_warning(14, variant="解除"))
        self.assertEqual(days, [])


class TestVerification(unittest.TestCase):
    """判定引擎核心规则。"""

    def setUp(self):
        """构造 3 月样例：3/14-15 大同暴雪过程（不含全省覆盖）。"""
        self.case = _case(
            "2025-03-14",
            "2025-03-15",
            "3 月 14-15 日暴雪天气过程",
            ["暴雪", "雨雪"],
            ["大同"],
            case_id="case-baoxue",
        )
        self.actuals = build_actuals([self.case])

    def test_hit(self):
        """3/14 大同暴雪预警 → 命中。"""
        warning = _warning(14, warning_type="暴雪", area_text="大同市、朔州东北部")
        result, hit_on = verify_warning(warning, self.actuals)
        self.assertEqual(result, "hit")
        self.assertIsNotNone(hit_on)

    def test_family_match(self):
        """预警"降雪"与实况"暴雪"同族 → 命中。"""
        warning = _warning(14, warning_type="降雪", area_text="大同市")
        self.assertEqual(verify_warning(warning, self.actuals)[0], "hit")

    def test_false_alarm(self):
        """预警覆盖忻州但无实况 → 空报。"""
        warning = _warning(14, warning_type="暴雪", area_text="忻州市")
        self.assertEqual(verify_warning(warning, self.actuals)[0], "false_alarm")

    def test_second_day_window(self):
        """次日生效：3/13 发布预警覆盖 3/14 实况 → 命中。"""
        warning = _warning(13, warning_type="暴雪", area_text="大同市")
        self.assertEqual(verify_warning(warning, self.actuals)[0], "hit")

    def test_missed_case(self):
        """有实况过程但无对应预警 → 漏报（has_covering_warning=False）。"""
        self.assertFalse(has_covering_warning(self.case, []))
        self.assertTrue(
            has_covering_warning(
                self.case,
                [_warning(14, warning_type="暴雪", area_text="大同市")],
            )
        )

    def test_merge_same_day_level(self):
        """同日同灾种多发合并取最高等级。"""
        warnings = [
            _warning(14, warning_type="暴雨", level="蓝色", area_text="太原市"),
            _warning(14, warning_type="暴雨", level="橙色", area_text="太原市"),
        ]
        effective = build_effective_warnings(warnings)
        merged = effective[(date(2025, 3, 14), "暴雨")]
        self.assertEqual(merged.level, "橙色")
        # 次日（3/15）仍由 3/14 的橙色生效。
        merged_next = effective[(date(2025, 3, 15), "暴雨")]
        self.assertEqual(merged_next.level, "橙色")

    def test_upgrade_continues_window(self):
        """跨天升级：3/15 发布升级，3/15 取最新（红）而非前一日（黄）。"""
        warnings = [
            _warning(14, warning_type="暴雨", level="黄色", area_text="太原市"),
            _warning(15, warning_type="暴雨", level="红色", variant="升级发布", area_text="太原市"),
        ]
        effective = build_effective_warnings(warnings)
        self.assertEqual(effective[(date(2025, 3, 14), "暴雨")].level, "黄色")
        self.assertEqual(effective[(date(2025, 3, 15), "暴雨")].level, "红色")
        self.assertEqual(effective[(date(2025, 3, 16), "暴雨")].level, "红色")


class TestMonthlyAndHeatmap(unittest.TestCase):
    """月度汇总、热力图与明细。"""

    def test_monthly(self):
        """3 月：2 条命中 + 1 条空报，1 个漏报过程（太原大风无预警）。"""
        warnings = [
            _warning(14, warning_type="暴雪", area_text="大同市"),
            _warning(14, warning_type="暴雪", area_text="忻州市"),
            _warning(13, warning_type="降雪", area_text="大同市"),
        ]
        cases = [
            _case(
                "2025-03-14",
                "2025-03-15",
                "3 月 14-15 日暴雪天气过程",
                ["暴雪", "雨雪"],
                ["大同"],
                case_id="case-1",
            ),
            _case(
                "2025-03-14",
                "2025-03-15",
                "3 月 14-15 日大风天气过程",
                ["大风"],
                ["太原"],
                case_id="case-2",
            ),
        ]
        result = monthly_verification("2025-03", warnings, cases)
        self.assertEqual(result["issued"], 3)
        self.assertEqual(result["hit"], 2)  # 大同暴雪 + 13日降雪次日生效
        self.assertEqual(result["false_alarm"], 1)  # 忻州
        self.assertEqual(result["miss"], 1)  # 太原大风过程无覆盖预警

    def test_heatmap_cell(self):
        """热力图：3/14 大同 = 命中，3/14 忻州 = 预警（空报候选）。"""
        warnings = [
            _warning(14, warning_type="暴雪", area_text="大同市、忻州市"),
        ]
        cases = [
            _case(
                "2025-03-14",
                "2025-03-15",
                "3 月 14-15 日暴雪天气过程",
                ["暴雪"],
                ["大同"],
                case_id="case-1",
            )
        ]
        heat = heatmap_verification("2025-03", warnings, cases)
        self.assertEqual(heat["matrix"]["大同"]["2025-03-14"], "hit")
        self.assertEqual(heat["matrix"]["忻州"]["2025-03-14"], "warning")

    def test_detail(self):
        """明细：3 月预警带关联过程与判定结果。"""
        warnings = [
            _warning(14, warning_type="暴雪", area_text="大同市"),
        ]
        cases = [
            _case(
                "2025-03-14",
                "2025-03-15",
                "3 月 14-15 日暴雪天气过程",
                ["暴雪"],
                ["大同"],
                case_id="case-1",
            )
        ]
        items = detail_verification("2025-03", warnings, cases)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["result"], "hit")
        self.assertEqual(items[0]["case"]["title"], "3 月 14-15 日暴雪天气过程")


if __name__ == "__main__":
    unittest.main()
