"""PostgreSQL 结构化过滤 SQL 编译测试。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings
from app.services.query.models import MetricFilter, QueryFilters
from app.storage.postgres.query_repository import build_case_filter_sql, count_cases


class TestCaseFilterSql(unittest.TestCase):
    """SQL 必须参数化并正确展开灾种、区域、月日与指标。"""

    def test_compiles_all_filter_types(self):
        """多种过滤条件应使用 AND 连接且全部参数化。"""
        filters = QueryFilters(
            disasters=("暴雨",),
            regions=("晋中",),
            start_month_day=723,
            end_month_day=726,
            metrics=(MetricFilter(code="wind_gust_max_speed", min_value=25),),
        )

        where_sql, params = build_case_filter_sql(filters)

        self.assertIn("case_disaster", where_sql)
        self.assertIn("case_region", where_sql)
        self.assertIn("EXTRACT(MONTH", where_sql)
        self.assertIn("case_metric_value", where_sql)
        self.assertIn("大暴雨", params[0])
        self.assertIn("山西中部", params[2])
        self.assertEqual(params[4], 726)
        self.assertEqual(params[5], 723)
        self.assertEqual(params[6], "wind_gust_max_speed")
        self.assertEqual(params[7], 25)
        self.assertEqual(len(params), 8)

    def test_primary_disaster_only_adds_predicate(self):
        """主灾种过滤应加入 is_primary 条件。"""
        where_sql, _params = build_case_filter_sql(
            QueryFilters(disasters=("高温",), primary_disaster_only=True)
        )

        self.assertIn("cd.is_primary = TRUE", where_sql)

    def test_province_region_query_includes_regionless_cases(self):
        """全省查询应命中无区域标签的个例，且区域条件必须整体加括号防止优先级拆分。"""
        where_sql, params = build_case_filter_sql(
            QueryFilters(year=2025, regions=("山西",), start_month_day=701, end_month_day=731)
        )

        self.assertIn("NOT EXISTS (SELECT 1 FROM case_region cr2", where_sql)
        self.assertIn("(EXISTS (SELECT 1 FROM case_region cr", where_sql)
        # 括号必须闭合在区域条件末尾，避免 OR 分支脱离 year/MMDD 约束。
        self.assertRegex(
            where_sql,
            r"\)\) AND c\.year = %s",
        )

    def test_city_region_query_has_no_regionless_fallback(self):
        """城市查询不应包含无区域标签个例的回退分支。"""
        where_sql, _params = build_case_filter_sql(
            QueryFilters(regions=("太原",))
        )

        self.assertIn("case_region cr", where_sql)
        self.assertNotIn("NOT EXISTS (SELECT 1 FROM case_region cr2", where_sql)

    def test_empty_filters_have_no_where_clause(self):
        """空条件不应生成 WHERE 或参数。"""
        where_sql, params = build_case_filter_sql(QueryFilters())

        self.assertEqual(where_sql, "")
        self.assertEqual(params, ())


class TestCountCases(unittest.TestCase):
    """count_cases 必须返回确定性总数、分组与个例清单。"""

    def _fake_connection(self) -> MagicMock:
        """构造按调用顺序返回计数/个例/分组结果的伪连接。"""
        connection = MagicMock()
        connection.__enter__.return_value = connection
        cursor_total = MagicMock()
        cursor_total.fetchone.return_value = {"total": 6}
        cursor_ids = MagicMock()
        cursor_ids.fetchall.return_value = [
            {"case_id": "c1"}, {"case_id": "c2"}, {"case_id": "c3"},
        ]
        cursor_group = MagicMock()
        cursor_group.fetchall.return_value = [
            {"group_key": 7, "cnt": 6, "dimension": "month"},
        ]
        connection.execute.side_effect = [cursor_total, cursor_ids, cursor_group]
        return connection

    def test_count_cases_returns_total_groups_and_ids(self) -> None:
        """总数、分组与个例清单应全部返回。"""
        connection = self._fake_connection()
        with patch(
            "app.storage.postgres.query_repository.psycopg.connect",
            return_value=connection,
        ):
            result = count_cases(
                Settings.from_env(),
                QueryFilters(year=2025),
                group_by=("month",),
                limit=100,
            )

        self.assertEqual(result["total"], 6)
        self.assertEqual(result["case_ids"], ["c1", "c2", "c3"])
        self.assertEqual(result["groups"], [
            {"key": "7", "count": 6, "dimension": "month"},
        ])

    def test_count_cases_unknown_dimension_ignored(self) -> None:
        """未知分组维度应被忽略且不执行分组查询。"""
        connection = self._fake_connection()
        with patch(
            "app.storage.postgres.query_repository.psycopg.connect",
            return_value=connection,
        ):
            result = count_cases(
                Settings.from_env(),
                QueryFilters(),
                group_by=("任意维度",),
            )

        self.assertEqual(result["total"], 6)
        self.assertEqual(result["groups"], [])
        # total + case_ids 两次 execute，无分组查询。
        self.assertEqual(connection.execute.call_count, 2)


    def test_count_cases_with_disasters_adds_window_stats(self) -> None:
        """带灾种过滤时，应额外返回时间窗全量统计与缺失灾种提示。"""

        def make_count_conn(total: int, ids: list[str]) -> MagicMock:
            """构造计数连接：total + ids 两次 execute。"""
            conn = MagicMock()
            conn.__enter__.return_value = conn
            cur_total = MagicMock()
            cur_total.fetchone.return_value = {"total": total}
            cur_ids = MagicMock()
            cur_ids.fetchall.return_value = [{"case_id": cid} for cid in ids]
            conn.execute.side_effect = [cur_total, cur_ids]
            return conn

        def make_group_conn(groups: list[tuple[str, int]]) -> MagicMock:
            """构造分组连接：单次 execute 返回分组行。"""
            conn = MagicMock()
            conn.__enter__.return_value = conn
            cur_group = MagicMock()
            cur_group.fetchall.return_value = [
                {"group_key": key, "cnt": cnt, "dimension": "disaster"}
                for key, cnt in groups
            ]
            conn.execute.return_value = cur_group
            return conn

        # 连接 1：过滤后计数（total=4）+ 个例。
        conn_filtered = make_count_conn(4, ["c1", "c2", "c3", "c4"])
        # 连接 2：按灾种分组（无高温）。
        conn_filtered_groups = make_group_conn([("暴雨", 3), ("强降水", 2)])
        # 连接 3：时间窗全量计数（total=6）+ 全量个例。
        conn_window = make_count_conn(6, ["c1", "c2", "c3", "c4", "c5", "c6"])
        # 连接 4：时间窗按灾种分组（含高温）。
        conn_window_groups = make_group_conn([("暴雨", 3), ("强降水", 2), ("高温", 2)])
        with patch(
            "app.storage.postgres.query_repository.psycopg.connect",
            side_effect=[conn_filtered, conn_filtered_groups, conn_window, conn_window_groups],
        ):
            result = count_cases(
                Settings.from_env(),
                QueryFilters(disasters=("暴雨",), year=2025),
                group_by=("disaster",),
                limit=100,
            )

        self.assertEqual(result["total"], 4)
        self.assertEqual(result["window_total"], 6)
        self.assertEqual(result["window_case_ids"], ["c1", "c2", "c3", "c4", "c5", "c6"])
        self.assertEqual(result["suggested_missing_disasters"], ["高温"])

    def test_count_cases_without_disasters_skips_window_stats(self) -> None:
        """未传灾种时不应追加时间窗全量统计（保持原有行为）。"""
        connection = self._fake_connection()
        with patch(
            "app.storage.postgres.query_repository.psycopg.connect",
            return_value=connection,
        ):
            result = count_cases(
                Settings.from_env(),
                QueryFilters(year=2025, regions=("山西",)),
                group_by=("month",),
                limit=100,
            )

        self.assertEqual(result["total"], 6)
        self.assertNotIn("window_total", result)
        self.assertNotIn("suggested_missing_disasters", result)
        # total + ids + group 三次 execute，不触发 window 统计。
        self.assertEqual(connection.execute.call_count, 3)


if __name__ == "__main__":
    unittest.main()
