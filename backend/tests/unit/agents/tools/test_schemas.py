"""工具契约单元测试：参数校验与契约枚举。"""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from app.agents.tools.schemas import (
    METRIC_CONTRACT,
    PgCountParams,
    PgSearchParams,
)


class TestPgSearchParams(unittest.TestCase):
    """pg_find_cases 参数契约校验。"""

    def test_valid_params(self) -> None:
        """合法参数通过校验。"""
        params = PgSearchParams(
            disasters=["高温"],
            metrics=["temp_max"],
            year=2025,
        )
        self.assertEqual(params.metrics, ["temp_max"])

    def test_invalid_disaster_rejected(self) -> None:
        """不在契约枚举内的灾种被拒绝。"""
        with self.assertRaises(ValidationError):
            PgSearchParams(disasters=["龙卷风"])

    def test_invalid_metric_rejected(self) -> None:
        """不在契约枚举内的指标被拒绝。"""
        with self.assertRaises(ValidationError):
            PgSearchParams(metrics=["temperature_avg"])

    def test_metric_contract_contains_temp_max(self) -> None:
        """契约枚举包含 temp_max。"""
        self.assertIn("temp_max", METRIC_CONTRACT)

    def test_case_ids_whitelist_field(self) -> None:
        """pg_find_cases 支持 case_ids 白名单（非空时忽略其他条件）。"""
        params = PgSearchParams(case_ids=["c1", "c2"], disasters=["暴雨"])
        self.assertEqual(params.case_ids, ["c1", "c2"])
        self.assertIsNone(PgSearchParams().case_ids)


class TestPgCountParams(unittest.TestCase):
    """pg_count_cases 参数契约校验：分组维度受约束枚举。"""

    def test_valid_params(self) -> None:
        """合法参数（含受约束 group_by）通过校验。"""
        params = PgCountParams(
            disasters=["高温"],
            metrics=["temp_max"],
            year=2025,
            group_by=["month", "disaster"],
        )
        self.assertEqual(params.group_by, ["month", "disaster"])

    def test_invalid_group_by_rejected(self) -> None:
        """不在受约束枚举内的分组维度被拒绝。"""
        with self.assertRaises(ValidationError):
            PgCountParams(group_by=["任意表达式"])

    def test_invalid_disaster_rejected(self) -> None:
        """不在契约枚举内的灾种被拒绝。"""
        with self.assertRaises(ValidationError):
            PgCountParams(disasters=["龙卷风"])

    def test_empty_group_by_allowed(self) -> None:
        """group_by 为空时只统计总数。"""
        params = PgCountParams(year=2025)
        self.assertEqual(params.group_by, [])


if __name__ == "__main__":
    unittest.main()
