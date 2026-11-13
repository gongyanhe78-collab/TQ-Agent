"""区域反向匹配词表测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.domain.taxonomy import region_names_for_match


class TestRegionMatchExpansion(unittest.TestCase):
    """城市查询应覆盖包含该城市的区域标签。"""

    def test_city_matches_area_tags(self):
        """查询晋中时同时匹配山西中部相关区域标签。"""
        names = region_names_for_match("晋中")

        self.assertIn("晋中", names)
        self.assertIn("山西中部", names)

    def test_area_alias_matches_members_and_canonical(self):
        """晋北别名应覆盖规范区域和三个成员城市。"""
        names = region_names_for_match("晋北")

        self.assertIn("晋北", names)
        self.assertIn("山西北部", names)
        self.assertIn("大同", names)
        self.assertIn("朔州", names)
        self.assertIn("忻州", names)

    def test_province_matches_area_tags(self):
        """全省查询应命中全部大区域标签（晋北/晋南等），避免只按区域标注的个例漏检。"""
        names = region_names_for_match("山西")

        self.assertIn("晋北", names)
        self.assertIn("晋南", names)
        self.assertIn("山西中部", names)
        self.assertIn("西南部", names)
        self.assertIn("太原", names)
        self.assertIn("全省", names)


if __name__ == "__main__":
    unittest.main()
