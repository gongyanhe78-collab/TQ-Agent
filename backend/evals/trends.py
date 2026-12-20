"""评测趋势记录与历史趋势导入工具。

脚本入口保留在 scripts/ 下，核心实现统一收敛到本模块。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .db_records import import_history

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TREND_FILE = (
    PROJECT_ROOT / "docs" / "evals" / "trends" / "real-evaluation-trends.jsonl"
)


def record(report_path: Path, trend_path: Path) -> int:
    """把报告摘要追加为一行 JSONL。

    参数说明：
        report_path: 评测报告 JSON 路径。
        trend_path: 趋势文件路径（父目录自动创建）。
    返回：
        0 表示成功；2 表示报告缺失。
    """
    if not report_path.is_file():
        print(f"评测报告不存在：{report_path}")
        return 2
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    entry = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": payload.get("dataset_version"),
        "git_commit": payload.get("git_commit"),
        "real_model": payload.get("real_model"),
        "summary": payload.get("summary") or {},
        "failure_count": len(payload.get("failures") or []),
    }
    trend_path.parent.mkdir(parents=True, exist_ok=True)
    with trend_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"已记录到 {trend_path}")
    return 0


def record_trend_main() -> int:
    """趋势记录命令行入口。"""
    parser = argparse.ArgumentParser(description="记录评测趋势")
    parser.add_argument("--report", type=Path, default=Path(".tmp/eval-report.json"))
    parser.add_argument("--trend", type=Path, default=DEFAULT_TREND_FILE)
    args = parser.parse_args()
    return record(args.report, args.trend)


def seed_trends_main() -> int:
    """历史趋势导入命令行入口。"""
    parser = argparse.ArgumentParser(description="导入历史评测趋势到 eval_runs")
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="历史趋势文件或目录（默认 docs/evals/trends）",
    )
    args = parser.parse_args()
    return import_history(args.archive)
