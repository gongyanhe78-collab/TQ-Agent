"""Supervisor 证据充分性判定单元测试。"""

from __future__ import annotations

import unittest
from datetime import date

from app.agents.supervisor.evidence import judge_evidence_sufficient
from app.services.query.models import CaseEvidence, MetricEvidence


def _case(disasters=("高温",), metrics=None) -> CaseEvidence:
    """构造最小个例证据。"""
    return CaseEvidence(
        case_id="c1",
        case_code="2025-07-06",
        title="高温过程",
        start_date=date(2025, 7, 28),
        end_date=date(2025, 7, 31),
        disasters=disasters,
        metrics=tuple(metrics or []),
    )


class TestJudgeEvidenceSufficient(unittest.TestCase):
    """证据判定规则。"""

    def test_no_evidence_insufficient(self) -> None:
        """无任何证据时判定不充分。"""
        ok, reason = judge_evidence_sufficient({}, [], [])
        self.assertFalse(ok)
        self.assertIn("没有任何命中", reason)

    def test_location_question_with_location(self) -> None:
        """地点问句且指标含 location 时判定充分。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃",
            value=46.8, location="介休樊王", occurred_on=date(2025, 7, 29),
        )
        ok, _ = judge_evidence_sufficient(
            {"location_question": True},
            [_case(metrics=[metric])],
            [],
        )
        self.assertTrue(ok)

    def test_location_question_without_location(self) -> None:
        """地点问句且指标缺 location 且无原文时判定不充分（触发升级）。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃", value=46.8,
        )
        ok, reason = judge_evidence_sufficient(
            {"location_question": True},
            [_case(metrics=[metric])],
            [],
        )
        self.assertFalse(ok)
        self.assertIn("缺少 location", reason)

    def test_metric_codes_covered(self) -> None:
        """指标槽位被覆盖时判定充分。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃", value=46.8,
        )
        ok, _ = judge_evidence_sufficient(
            {"metric_codes": ["temp_max"]},
            [_case(metrics=[metric])],
            [],
        )
        self.assertTrue(ok)

    def test_city_level_with_station_location_insufficient(self) -> None:
        """市级问句但指标 location 仅为站点名时判定不足（升级 Milvus）。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃",
            value=46.8, location="介休樊王", occurred_on=date(2025, 7, 29),
        )
        ok, reason = judge_evidence_sufficient(
            {"location_question": True, "location_level": "city"},
            [_case(metrics=[metric])],
            [],
        )
        self.assertFalse(ok)
        self.assertIn("市级", reason)

    def test_city_level_with_city_location_sufficient(self) -> None:
        """指标 location 直接含市级地名时判定充分。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃",
            value=46.8, location="运城永济蒲津渡", occurred_on=date(2025, 7, 29),
        )
        ok, _ = judge_evidence_sufficient(
            {"location_question": True, "location_level": "city"},
            [_case(metrics=[metric])],
            [],
        )
        self.assertTrue(ok)

    def test_station_level_with_location_sufficient(self) -> None:
        """站点级问句且指标含站点 location 时判定充分。"""
        metric = MetricEvidence(
            code="temp_max", name="最高气温", unit="℃",
            value=46.8, location="介休樊王", occurred_on=date(2025, 7, 29),
        )
        ok, _ = judge_evidence_sufficient(
            {"location_question": True, "location_level": "station"},
            [_case(metrics=[metric])],
            [],
        )
        self.assertTrue(ok)

    def test_specific_date_not_covered_insufficient(self) -> None:
        """问题含具体日期但个例时间窗未覆盖时判定不足。"""
        case = _case()  # 2025-07-28 ~ 2025-07-31
        ok, reason = judge_evidence_sufficient(
            {"start_date": "2025-07-20"},
            [case],
            [],
        )
        self.assertFalse(ok)
        self.assertIn("未覆盖日期 2025-07-20", reason)

    def test_specific_date_covered_sufficient(self) -> None:
        """个例时间窗覆盖问题日期时判定充分。"""
        case = _case()  # 2025-07-28 ~ 2025-07-31
        ok, _ = judge_evidence_sufficient(
            {"start_date": "2025-07-28"},
            [case],
            [],
        )
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
