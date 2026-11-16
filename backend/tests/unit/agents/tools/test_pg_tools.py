"""pg_find_cases 白名单行为单元测试（方案1：跨轮指代硬白名单）。"""

from __future__ import annotations

import unittest
from datetime import date
from unittest.mock import patch

from app.agents.tools.pg_tools import pg_find_cases
from app.agents.tools.schemas import PgSearchParams
from app.core.config import Settings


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
        """case_ids 非空：走 load_cases_by_ids，不触发 find_cases。"""
        settings = _settings()
        params = PgSearchParams(
            case_ids=["c1"],
            start_date="2025-02-01",
            end_date="2025-02-28",
            disasters=["暴雨"],
        )
        with patch("app.agents.tools.pg_tools.load_cases_by_ids", return_value=[_row("c1", "2025-02-01")]) as load_mock, \
             patch("app.agents.tools.pg_tools.find_cases") as find_mock:
            result = pg_find_cases(settings, params)
        load_mock.assert_called_once_with(settings, ["c1"])
        find_mock.assert_not_called()
        self.assertEqual(result["mode"], "whitelist")
        self.assertEqual(result["cases"][0]["case_id"], "c1")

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


if __name__ == "__main__":
    unittest.main()
