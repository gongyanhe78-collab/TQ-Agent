"""预警 PostgreSQL 写入仓库单元测试（mock psycopg，不依赖真实数据库）。"""

import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings
from app.domain.models import CaseWarning, Warning
from app.storage.postgres.warning_repository import (
    delete_warnings_by_source_pdf,
    insert_warnings,
    link_case_warnings,
)


def _settings() -> Settings:
    """构造最小可用配置（读取项目 .env，仅仓库函数需要 postgres_dsn 等字段）。"""
    return Settings.from_env()


def _warning(day: int = 14, warning_type: str = "暴雪", level: str = "黄色") -> Warning:
    """构造测试预警。"""
    return Warning(
        warning_type=warning_type,
        level=level,
        issue_time=datetime(2025, 3, day, 15, 10),
        variant=None,
        area_text="大同、朔州东部",
        content="预计未来 24 小时预警区域降雪量将达 10 毫米以上。",
        source_pdf="FST2025-3.pdf",
        month_report="2025-03",
        is_attached=False,
    )


class TestWarningRepository(unittest.TestCase):
    """预警写入/删除/关联仓库。"""

    def _mock_connection(self) -> MagicMock:
        """构造支持上下文管理器的伪连接与游标。"""
        connection = MagicMock()
        connection.__enter__.return_value = connection
        cursor = MagicMock()
        cursor.__enter__.return_value = cursor
        connection.cursor.return_value = cursor
        connection.execute.return_value = cursor
        return connection, cursor

    def test_delete_warnings_by_source_pdf(self):
        """按 source_pdf 删除预警，返回删除条数。"""
        connection, cursor = self._mock_connection()
        cursor.rowcount = 12
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            deleted = delete_warnings_by_source_pdf(_settings(), "FST2025-3.pdf")
        self.assertEqual(deleted, 12)
        args = connection.execute.call_args[0]
        self.assertIn("DELETE FROM warning", args[0])
        self.assertEqual(args[1], ("FST2025-3.pdf",))

    def test_insert_warnings_new(self):
        """新预警应插入并返回幂等键映射。"""
        connection, cursor = self._mock_connection()
        cursor.fetchone.return_value = None  # 无既有记录
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(_settings(), [_warning()])
        self.assertEqual(len(mapping), 1)
        key = ("2025-03-14T15:10:00", "暴雪", "黄色", "")
        self.assertIn(key, mapping)
        # 插入 SQL 必须含 issue_time 等字段
        insert_sql = cursor.execute.call_args_list[1][0][0]
        self.assertIn("INSERT INTO warning", insert_sql)
        self.assertIn("issue_time", insert_sql)

    def test_insert_warnings_dedupe(self):
        """同键预警复用既有 warning_id，不重复插入。"""
        connection, cursor = self._mock_connection()
        cursor.fetchone.return_value = ("existing-id",)
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(
                _settings(),
                [_warning(), _warning()],
            )
        self.assertEqual(len(mapping), 1)
        self.assertEqual(list(mapping.values())[0], "existing-id")
        # 只有 SELECT 无 INSERT
        self.assertEqual(
            sum(1 for call in cursor.execute.call_args_list if "INSERT INTO warning" in call[0][0]),
            0,
        )

    def test_insert_warnings_none_issue_time_placeholder(self):
        """无发布时间的预警用报告月 1 日 00:00 占位。"""
        connection, cursor = self._mock_connection()
        cursor.fetchone.return_value = None
        warning = _warning()
        warning.issue_time = None
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(_settings(), [warning])
        self.assertIn(("2025-03-01T00:00:00", "暴雪", "黄色", ""), mapping)

    def test_link_case_warnings(self):
        """关联写入 case_warning 并回写 is_attached。"""
        connection, cursor = self._mock_connection()
        warning = _warning()
        key = ("2025-03-14T15:10:00", "暴雪", "黄色", "")
        links = [
            CaseWarning(
                case_id="c1",
                warning_type="暴雪",
                level="黄色",
                issue_time=warning.issue_time,
                relation="temporal",
                phase="during",
                confidence=0.90,
            )
        ]
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            written = link_case_warnings(_settings(), links, {key: "w1"})
        self.assertEqual(written, 1)
        sql_calls = [call[0][0] for call in cursor.execute.call_args_list]
        self.assertTrue(any("INSERT INTO case_warning" in s for s in sql_calls))
        self.assertIn("ON CONFLICT", "\n".join(sql_calls))
        # 关联成功后回写 warning.is_attached
        self.assertTrue(any("UPDATE warning SET is_attached = TRUE" in s for s in sql_calls))

    def test_insert_warnings_variant_gets_plain_key(self):
        """带（变更）等 variant 的预警也要写入不含 variant 的键，保证关联可命中。"""
        connection, cursor = self._mock_connection()
        cursor.fetchone.return_value = None  # 无既有记录
        warning = _warning()
        warning.variant = "（变更）"
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(_settings(), [warning])
        self.assertIn(("2025-03-14T15:10:00", "暴雪", "黄色", "（变更）"), mapping)
        self.assertIn(("2025-03-14T15:10:00", "暴雪", "黄色", ""), mapping)
        self.assertEqual(
            mapping[("2025-03-14T15:10:00", "暴雪", "黄色", "")],
            mapping[("2025-03-14T15:10:00", "暴雪", "黄色", "（变更）")],
        )

    def test_insert_warnings_existing_row_gets_plain_key(self):
        """既有记录命中时同样写入不含 variant 的键。"""
        connection, cursor = self._mock_connection()
        cursor.fetchone.return_value = ("existing-id",)
        warning = _warning()
        warning.variant = "（变更）"
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(_settings(), [warning])
        self.assertEqual(mapping[("2025-03-14T15:10:00", "暴雪", "黄色", "")], "existing-id")

    def test_link_case_warnings_variant_warning(self):
        """带 variant 的预警通过不含 variant 的键完成关联。"""
        connection, cursor = self._mock_connection()
        warning = _warning()
        warning.variant = "（变更）"
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            mapping = insert_warnings(_settings(), [warning])
        links = [
            CaseWarning(
                case_id="c1",
                warning_type="暴雪",
                level="黄色",
                issue_time=warning.issue_time,
                relation="temporal",
                phase="during",
                confidence=0.90,
            )
        ]
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            written = link_case_warnings(_settings(), links, mapping)
        self.assertEqual(written, 1)

    def test_link_case_warnings_missing_warning_id(self):
        """warning_id 缺失的关联应跳过。"""
        connection, cursor = self._mock_connection()
        links = [
            CaseWarning(
                case_id="c1",
                warning_type="暴雪",
                level="黄色",
                issue_time=datetime(2025, 3, 14, 15, 10),
                relation="temporal",
                phase="during",
                confidence=0.90,
            )
        ]
        with patch("app.storage.postgres.warning_repository.psycopg.connect", return_value=connection):
            written = link_case_warnings(_settings(), links, {})
        self.assertEqual(written, 0)


if __name__ == "__main__":
    unittest.main()