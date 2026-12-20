"""normalize_query：输入标准化（灾种/区域/日期抽取、复合灾种主次划分、固定 top3）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.matching.normalize import normalize_query


class TestNormalizeQuery(unittest.TestCase):
    """查询画像归一化的各种输入形态。"""

    def test_structured_form_only(self) -> None:
        """只有结构化表单字段时，query 正确透传灾种/区域/日期。"""
        query = normalize_query({
            "disaster_types": ["暴雨"],
            "affected_areas": ["晋南"],
            "start_date": "2025-07-02",
            "end_date": "2025-07-03",
        })
        self.assertEqual(query["disaster_types"], ["暴雨"])
        self.assertEqual(query["affected_areas"], ["晋南"])
        self.assertEqual(query["start_date"], "2025-07-02")
        self.assertEqual(query["end_date"], "2025-07-03")
        self.assertEqual(query["months"], [7])
        self.assertIn("灾种：暴雨", query["query_text"])

    def test_raw_query_extracts_disaster(self) -> None:
        """自然语言补充文本中的灾种词能被自动抽取。"""
        query = normalize_query({"raw_query": "这次短时强降水过程强度很大"})
        self.assertIn("短时强降水", query["disaster_types"])

    def test_region_alias_from_text(self) -> None:
        """原文出现区域别名时自动补充到 affected_areas。"""
        query = normalize_query({"raw_query": "晋南的这次过程降水明显"})
        self.assertIn("晋南", query["affected_areas"])

    def test_date_parsing_months(self) -> None:
        """日期文本解析出月份；精确日期优先。"""
        query = normalize_query({"date": "2025年7月", "raw_query": "7月的暴雨"})
        self.assertIn(7, query["months"])

    def test_composite_disaster_primary_secondary(self) -> None:
        """复合灾种按原文证据强度划分主次灾种。"""
        query = normalize_query({
            "disaster_types": ["暴雨", "大风"],
            "raw_query": "暴雨强度很大，局部伴随大风",
        })
        self.assertIn("暴雨", query["primary_disaster_types"])
        importance = query["disaster_importance"]
        self.assertIn("暴雨", importance)
        self.assertIn("大风", importance)

    def test_top_n_fixed_3(self) -> None:
        """即使请求携带 top_n 字段，query 仍固定为 3。"""
        query = normalize_query({"disaster_types": ["暴雨"], "top_n": 10})
        self.assertEqual(query["top_n"], 3)


if __name__ == "__main__":
    unittest.main()
