"""评测门禁与趋势工具单元测试。"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.gate import check_report, compare
from evals.runners.harness import GATE_THRESHOLDS
from evals.trends import record


def _write_json(path: Path, payload: dict) -> Path:
    """写出测试用 JSON 报告。"""
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _passing_summary() -> dict[str, float]:
    """构造刚好达到全部门禁阈值的摘要。"""
    summary = {metric: threshold for metric, threshold in GATE_THRESHOLDS.items()}
    summary["evidence_id_scoped_count"] = 1.0
    return summary


class GateToolsTest(unittest.TestCase):
    """验证门禁检查与基线对比保持原有退出码语义。"""

    def test_check_report_passes(self) -> None:
        """全部指标达标时返回 0。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(
                Path(tmp) / "report.json",
                {"dataset_version": "test", "real_model": False, "summary": _passing_summary()},
            )
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_report(path), 0)

    def test_check_report_skips_unscoped_evidence(self) -> None:
        """运行期未暴露 chunk_id 时跳过 evidence_id_hit_rate。"""
        summary = _passing_summary()
        summary["evidence_id_hit_rate"] = 0.0
        summary["evidence_id_scoped_count"] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(Path(tmp) / "report.json", {"summary": summary})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_report(path), 0)

    def test_check_report_detects_low_metric(self) -> None:
        """任一指标低于阈值时返回 1。"""
        summary = _passing_summary()
        summary["route_accuracy"] = 0.1
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_json(Path(tmp) / "report.json", {"summary": summary})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_report(path), 1)

    def test_check_report_missing_returns_2(self) -> None:
        """报告缺失时返回 2。"""
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(check_report(Path(tmp) / "missing.json"), 2)

    def test_compare_accepts_within_tolerance(self) -> None:
        """指标持平且达标时返回 0。"""
        summary = _passing_summary()
        with tempfile.TemporaryDirectory() as tmp:
            report = _write_json(Path(tmp) / "report.json", {"summary": summary})
            baseline = _write_json(Path(tmp) / "baseline.json", {"summary": summary})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare(report, baseline, 0.05), 0)

    def test_compare_rejects_regression(self) -> None:
        """指标跌破门禁或超出容差时返回 1。"""
        baseline_summary = _passing_summary()
        current_summary = _passing_summary()
        current_summary["route_accuracy"] = 0.1
        with tempfile.TemporaryDirectory() as tmp:
            report = _write_json(Path(tmp) / "report.json", {"summary": current_summary})
            baseline = _write_json(Path(tmp) / "baseline.json", {"summary": baseline_summary})
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare(report, baseline, 0.05), 1)

    def test_compare_missing_report_returns_2(self) -> None:
        """本次报告缺失时返回 2。"""
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(compare(Path(tmp) / "missing.json", Path(tmp) / "base.json", 0.05), 2)


class TrendToolsTest(unittest.TestCase):
    """验证趋势记录 JSONL 字段与追加行为。"""

    def test_record_appends_summary(self) -> None:
        """记录摘要时应保留失败样例计数并追加一行。"""
        with tempfile.TemporaryDirectory() as tmp:
            report = _write_json(
                Path(tmp) / "report.json",
                {
                    "dataset_version": "golden-v1",
                    "git_commit": "abc123",
                    "real_model": True,
                    "summary": {"route_accuracy": 0.9},
                    "failures": [{"case_id": "c1"}],
                },
            )
            trend = Path(tmp) / "trends" / "trend.jsonl"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(record(report, trend), 0)
                self.assertEqual(record(report, trend), 0)
            lines = trend.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            entry = json.loads(lines[-1])
            self.assertEqual(entry["dataset_version"], "golden-v1")
            self.assertEqual(entry["failure_count"], 1)
            self.assertEqual(entry["summary"]["route_accuracy"], 0.9)

    def test_record_missing_report_returns_2(self) -> None:
        """报告缺失时不创建趋势文件并返回 2。"""
        with tempfile.TemporaryDirectory() as tmp:
            trend = Path(tmp) / "trend.jsonl"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(record(Path(tmp) / "missing.json", trend), 2)
            self.assertFalse(trend.exists())


if __name__ == "__main__":
    unittest.main()
