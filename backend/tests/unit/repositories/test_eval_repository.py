# -*- coding: utf-8 -*-
"""评测运行记录仓储单元测试：落库 / 趋势查询 / 历史导入幂等（SQLite）。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine

from app.db.base import Base
from app.repositories.eval_repository import import_jsonl, list_recent, save_report


def _report_dict(**overrides: object) -> dict:
    """构造一份最小评测报告字典。"""
    payload = {
        "git_commit": "abc123",
        "dataset_sha256": "sha",
        "dataset_version": "golden-v1",
        "started_at": "2026-12-16T00:00:00+00:00",
        "ended_at": "2026-12-16T00:10:00+00:00",
        "real_model": True,
        "summary": {"route_accuracy": 0.9, "case_hit_rate": 1.0},
        "results": [],
        "failures": [],
    }
    payload.update(overrides)
    return payload


class EvalRepositoryTestCase(unittest.TestCase):
    """共享 SQLite 引擎的仓储测试基类。"""

    def setUp(self) -> None:
        """建内存表。"""
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()


class TestSaveReport(EvalRepositoryTestCase):
    """评测报告落库与读取。"""

    def test_save_and_list_recent(self) -> None:
        """写入后能按 recorded_at 倒序读回，字段结构兼容前端。"""
        save_report(self.engine, _report_dict(ended_at="2026-12-16T00:10:00+00:00"), mode="golden", gate_passed=True)
        save_report(self.engine, _report_dict(ended_at="2026-12-16T00:20:00+00:00"), mode="golden", gate_passed=False)
        rows = list_recent(self.engine, limit=10)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["dataset_version"], "golden-v1")
        self.assertEqual(rows[0]["summary"]["route_accuracy"], 0.9)
        self.assertEqual(rows[0]["failure_count"], 0)
        self.assertIn("recorded_at", rows[0])
        self.assertEqual(rows[1]["gate_passed"], True)

    def test_limit_and_order(self) -> None:
        """limit 生效且按 recorded_at 倒序。"""
        for i in range(5):
            save_report(
                self.engine,
                _report_dict(ended_at=f"2026-12-16T00:{i:02d}:00+00:00"),
                mode="golden",
            )
        rows = list_recent(self.engine, limit=3)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["recorded_at"], "2026-12-16T00:04:00+00:00")

    def test_failure_count_from_failures(self) -> None:
        """failure_count 来自 failures 列表长度。"""
        report = _report_dict(failures=[{"case_id": "c1"}, {"case_id": "c2"}])
        save_report(self.engine, report, mode="golden")
        rows = list_recent(self.engine, limit=10)
        self.assertEqual(rows[0]["failure_count"], 2)


class TestImportJsonl(EvalRepositoryTestCase):
    """历史趋势 JSONL 导入与幂等。"""

    def _write_jsonl(self, lines: list[dict]) -> Path:
        """把行写入临时 JSONL 文件并返回路径。"""
        fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="trends-")
        with open(fd, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        return Path(path)

    def test_import_and_idempotent(self) -> None:
        """首次导入 N 条，重复导入不再新增。"""
        lines = [
            {
                "recorded_at": "2026-11-16T06:52:15.460777+00:00",
                "dataset_version": "golden-v1",
                "git_commit": "abc",
                "real_model": False,
                "summary": {"route_accuracy": 0.0},
                "failure_count": 30,
            },
            {
                "recorded_at": "2026-12-13T18:32:34.452777+00:00",
                "dataset_version": "golden-v1",
                "git_commit": "def",
                "real_model": True,
                "summary": {"route_accuracy": 0.85},
                "failure_count": 9,
            },
        ]
        path = self._write_jsonl(lines)
        self.assertEqual(import_jsonl(self.engine, path), 2)
        self.assertEqual(import_jsonl(self.engine, path), 0)
        rows = list_recent(self.engine, limit=10)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["mode"] == "imported" for row in rows))
        self.assertEqual(rows[0]["recorded_at"], "2026-12-13T18:32:34.452777+00:00")

    def test_import_skips_bad_lines(self) -> None:
        """坏行跳过，有效行导入。"""
        fd, path = tempfile.mkstemp(suffix=".jsonl", prefix="trends-")
        with open(fd, "w", encoding="utf-8") as handle:
            handle.write("not-json\n")
            handle.write(
                json.dumps(
                    {
                        "recorded_at": "2026-12-01T00:00:00+00:00",
                        "dataset_version": "golden-v1",
                        "summary": {"route_accuracy": 0.5},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        self.assertEqual(import_jsonl(self.engine, Path(path)), 1)

    def test_import_missing_file_returns_zero(self) -> None:
        """文件不存在时返回 0，不抛异常。"""
        self.assertEqual(import_jsonl(self.engine, Path("/no/such/trends.jsonl")), 0)


if __name__ == "__main__":
    unittest.main()