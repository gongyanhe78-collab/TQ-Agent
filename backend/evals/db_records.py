"""评测结果落库、历史趋势导入与 Git 提交号读取。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from .reports import report_to_dict

# 默认路径：仓库根 DEV-DOC/eval_data/golden_v1.json
DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2]
    / "DEV-DOC"
    / "eval_data"
    / "golden_v1.json"
)


def _record_to_db(report: Any, *, gate_passed: bool | None, report_json_path: str, report_md_path: str) -> None:
    """把评测报告写入 eval_runs；失败仅打印告警，不阻断评测结果。

    参数说明：
        report: EvaluationReport 对象。
        gate_passed: 门禁是否达标；未跑门禁为 None。
        report_json_path/report_md_path: 报告文件路径（可选，写入 DB 供追溯）。
    """
    try:
        from app.core.config import Settings
        from app.db.base import create_db_engine
        from app.db.eval_repository import save_report

        engine = create_db_engine(Settings.from_env())
        saved = save_report(
            engine,
            report_to_dict(report),
            mode="golden",
            gate_passed=gate_passed,
            report_json_path=report_json_path,
            report_md_path=report_md_path,
        )
        print(f"已写库 eval_runs id={saved.get('id')} recorded_at={saved.get('recorded_at')}")
    except Exception as exc:  # noqa: BLE001 - 落库失败不阻断评测
        print(f"警告：评测落库失败（{exc}）")


def import_history(archive: Path | None = None) -> int:
    """把历史趋势 JSONL 导入 eval_runs（幂等）。

    参数说明：
        archive: 历史趋势文件或目录；为空时依次读取 EVAL_TREND_ARCHIVE 与默认目录。
    返回：
        0 表示成功；2 表示失败。
    """
    try:
        from app.core.config import Settings
        from app.db.base import create_db_engine
        from app.db.eval_repository import import_jsonl

        engine = create_db_engine(Settings.from_env())
        target = archive or Path(
            os.getenv(
                "EVAL_TREND_ARCHIVE",
                str(DEFAULT_DATASET.parents[2] / "docs" / "evals" / "trends"),
            )
        )
        files: list[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(target.glob("*.jsonl"))
        total = 0
        for path in files:
            count = import_jsonl(engine, path)
            total += count
            print(f"导入 {path}: {count} 条")
        print(f"历史导入完成，共 {total} 条")
        return 0
    except Exception as exc:  # noqa: BLE001 - 导入失败返回非零
        print(f"历史导入失败：{exc}")
        return 2


def _import_history(args: argparse.Namespace) -> int:
    """兼容 CLI 参数对象的历史趋势导入入口。

    参数说明：
        args: 命令行参数（--trend-archive 指定文件/目录）。
    返回：
        0 表示成功；2 表示失败。
    """
    return import_history(args.trend_archive)


def _git_commit() -> str:
    """读取当前 Git 提交短哈希；失败时返回 unknown。

    EVAL_GIT_COMMIT 环境变量优先（容器内无 .git，由宿主 wrapper 注入）。
    """
    env_commit = os.getenv("EVAL_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    try:
        import subprocess

        output = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return output.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"
