"""词表与映射规则单元测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain import (
    AREA_ALIASES,
    METRIC_DEFINITIONS,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
    expand_area,
    expand_disaster_family,
    is_standard_disaster,
    scan_regions,
)


class TestDisasterTaxonomy(unittest.TestCase):
    """灾种家族与标准灾种测试。"""

    def test_standard_count(self):
        """标准灾种数量应为 17 个。"""
        self.assertEqual(len(STANDARD_DISASTER_TYPES), 17)

    def test_family_expand(self):
        """暴雨家族应包含大暴雨、短时强降水等。"""
        family = expand_disaster_family("暴雨")
        self.assertIn("大暴雨", family)
        self.assertIn("短时强降水", family)

    def test_family_unknown(self):
        """未知灾种家族展开返回自身。"""
        self.assertEqual(expand_disaster_family("未知"), ("未知",))

    def test_broad_term_not_standard(self):
        """宽泛词"降水"不是标准灾种，"暴雨"是。"""
        self.assertFalse(is_standard_disaster("降水"))
        self.assertTrue(is_standard_disaster("暴雨"))


class TestRegionTaxonomy(unittest.TestCase):
    """区域别名与展开测试。"""

    def test_cities_count(self):
        """山西应恰好 11 个地级市。"""
        self.assertEqual(len(SHANXI_CITIES), 11)

    def test_expand_jinbei(self):
        """晋北 = 大同、朔州、忻州。"""
        self.assertEqual(expand_area("晋北"), ("大同", "朔州", "忻州"))

    def test_expand_middle(self):
        """山西中部 = 太原、阳泉、晋中、吕梁。"""
        self.assertEqual(expand_area("山西中部"), ("太原", "阳泉", "晋中", "吕梁"))

    def test_expand_city_jinzhong(self):
        """晋中是城市，不展开为 4 市。"""
        self.assertEqual(expand_area("晋中"), ("晋中",))

    def test_scan_regions(self):
        """文本区域扫描：山西中部与晋北应同时命中。"""
        found = scan_regions("山西中部和晋北出现降水")
        names = [name for name, _kind in found]
        self.assertIn("山西中部", names)
        self.assertIn("晋北", names)

    def test_area_alias_count(self):
        """区域别名不少于 20 个。"""
        self.assertGreaterEqual(len(AREA_ALIASES), 20)


class TestMetricDefinitions(unittest.TestCase):
    """指标字典测试。"""

    def test_metric_count(self):
        """指标定义不少于 38 个。"""
        self.assertGreaterEqual(len(METRIC_DEFINITIONS), 38)

    def test_metric_entry(self):
        """极大风速指标：名称与单位正确。"""
        entry = METRIC_DEFINITIONS["wind_gust_max_speed"]
        self.assertEqual(entry[0], "极大风速")
        self.assertEqual(entry[2], "m/s")


if __name__ == "__main__":
    unittest.main()
