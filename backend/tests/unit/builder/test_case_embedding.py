"""个例画像文本测试。"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.case_embedding import build_case_profile_text
from app.domain import (
    CaseDisaster,
    CaseMetricValue,
    CaseRecord,
    CaseRegion,
    ParsedCase,
)


class TestCaseProfileText(unittest.TestCase):
    """个例画像应包含标题、灾种、区域与关键指标。"""

    def test_profile_contains_case_context(self):
        """画像文本应覆盖个例检索需要的核心字段。"""
        parsed = ParsedCase(
            case=CaseRecord(
                title="7 月 23-26日北部暴雨过程",
                year=2025,
                summary="北部出现大范围暴雨。",
                weather_facts="过程最大降水量303mm。",
            ),
            disasters=[
                CaseDisaster("暴雨", is_primary=True),
                CaseDisaster("大风"),
            ],
            regions=[CaseRegion("大同"), CaseRegion("忻州")],
            metrics=[
                CaseMetricValue(
                    metric_code="precipitation_total_max",
                    value=303.0,
                    location="天镇",
                )
            ],
        )

        text = build_case_profile_text(parsed)

        self.assertIn("7 月 23-26日北部暴雨过程", text)
        self.assertIn("暴雨", text)
        self.assertIn("大同", text)
        self.assertIn("precipitation_total_max=303.0", text)
        self.assertIn("天镇", text)
