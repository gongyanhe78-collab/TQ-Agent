"""pg_find_cases 白名单行为单元测试（方案1：跨轮指代硬白名单 + 非法 case_id 校验）。"""

from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

from app.agents.tools.pg_tools import pg_find_cases
from app.agents.tools.schemas import PgSearchParams
from app.core.config import Settings

# 合法 UUID 样例（与 case_record 表一致的小写标准格式）。
VALID_CASE_ID = "b107bdf4-9cca-4460-9cfc-2f9ea3bd89eb"


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _row(case_id: str, code: str) -> dict:
    """构造 PG 行（_attach_children 形态：disasters 为字典列表）。"""
    return {
        "case_id": case_id,
        "case_code": code,
        "title": "个例",
        "start_date": date(2025, 2, 5),
        "end_date": date(2025, 2, 8),
        "disasters": [{"name": "寒潮"}],
        "regions": ["山西"],
        "metrics": [],
        "warnings": [],
    }


class TestPgFindCasesWhitelist(unittest.TestCase):
    """传入 case_ids 时只按白名单加载，忽略其它过滤条件。"""

    def test_case_ids_ignores_other_filters(self) -> None:
        """case_ids 非空（合法 UUID）：走 load_cases_by_ids，不触发 find_cases。"""
        settings = _settings()
        params = PgSearchParams(
            case_ids=[VALID_CASE_ID],
            start_date="2025-02-01",
            end_date="2025-02-28",
            disasters=["暴雨"],
        )
        with patch("app.agents.tools.pg_tools.load_cases_by_ids", return_value=[_row(VALID_CASE_ID, "2025-02-01")]) as load_mock, \
             patch("app.agents.tools.pg_tools.find_cases") as find_mock:
            result = pg_find_cases(settings, params)
        load_mock.assert_called_once_with(settings, [VALID_CASE_ID])
        find_mock.assert_not_called()
        self.assertEqual(result["mode"], "whitelist")
        self.assertEqual(result["cases"][0]["case_id"], VALID_CASE_ID)

    def test_no_case_ids_uses_find_cases(self) -> None:
        """未传 case_ids：保持原有 find_cases 行为，不误入白名单分支。"""
        settings = _settings()
        params = PgSearchParams()
        with patch("app.agents.tools.pg_tools.load_cases_by_ids") as load_mock, \
             patch("app.agents.tools.pg_tools.find_cases", return_value=[]) as find_mock:
            result = pg_find_cases(settings, params)
        load_mock.assert_not_called()
        find_mock.assert_called_once()
        self.assertEqual(result["cases"], [])

    def test_all_invalid_case_ids_raises(self) -> None:
        """全部 case_id 非法（如模型转录错误少一位）时明确报错，而非静默返回空。"""
        settings = _settings()
        # b107df4-... 是真实案例中模型写错的 ID（少一个 b），不是合法 UUID。
        params = PgSearchParams(
            case_ids=["b107df4-9cca-4460-9cfc-2f9ea3bd89eb", "c1", ""],
        )
        with patch("app.agents.tools.pg_tools.load_cases_by_ids") as load_mock:
            with self.assertRaises(ValueError) as ctx:
                pg_find_cases(settings, params)
        load_mock.assert_not_called()
        self.assertIn("case_id", str(ctx.exception))
        self.assertIn("b107df4-9cca-4460-9cfc-2f9ea3bd89eb", str(ctx.exception))

    def test_mixed_case_ids_returns_warning(self) -> None:
        """部分非法：只查合法部分，返回 warnings 提示被忽略的非法 ID。"""
        settings = _settings()
        params = PgSearchParams(case_ids=[VALID_CASE_ID, "b107df4-9cca-4460-9cfc-2f9ea3bd89eb"])
        with patch("app.agents.tools.pg_tools.load_cases_by_ids", return_value=[_row(VALID_CASE_ID, "2025-01-01")]) as load_mock:
            result = pg_find_cases(settings, params)
        load_mock.assert_called_once_with(settings, [VALID_CASE_ID])
        self.assertEqual(result["mode"], "whitelist")
        self.assertEqual(len(result["cases"]), 1)
        self.assertIn("非法", result["warnings"][0])

    def test_case_id_normalized_to_lowercase(self) -> None:
        """大写/带空白的 UUID 规范化为小写标准格式再查询。"""
        settings = _settings()
        params = PgSearchParams(case_ids=["  B107BDF4-9CCA-4460-9CFC-2F9EA3BD89EB  "])
        with patch("app.agents.tools.pg_tools.load_cases_by_ids", return_value=[_row(VALID_CASE_ID, "2025-01-01")]) as load_mock:
            result = pg_find_cases(settings, params)
        load_mock.assert_called_once_with(settings, [VALID_CASE_ID])
        self.assertEqual(result["cases"][0]["case_id"], VALID_CASE_ID)


if __name__ == "__main__":
    unittest.main()
