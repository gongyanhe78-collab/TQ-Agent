# -*- coding: utf-8 -*-
"""把 docs/evals/trends/*.jsonl 历史评测趋势导入 eval_runs（幂等）。

用法（宿主机 conda 环境）：
    python scripts/seed_eval_trends.py [--archive docs/evals/trends]
说明：
    读取宿主机历史 JSONL（读文件）→ 连接容器 PostgreSQL（Settings 读 .env
    的 DATABASE_URL，指向 localhost:5432）→ 经 eval_repository.import_jsonl 幂等导入。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.db.base import create_db_engine  # noqa: E402
from app.repositories.eval_repository import import_jsonl  # noqa: E402


def main() -> int:
    """命令行入口：导入历史趋势并打印结果。"""
    parser = argparse.ArgumentParser(description="导入历史评测趋势到 eval_runs")
    parser.add_argument(
        "--archive",
        type=Path,
        default=PROJECT_ROOT / "docs" / "evals" / "trends",
        help="历史趋势文件或目录（默认 docs/evals/trends）",
    )
    args = parser.parse_args()
    engine = create_db_engine(Settings.from_env())
    archive = args.archive
    files: list[Path] = [archive] if archive.is_file() else sorted(archive.glob("*.jsonl"))
    total = 0
    for path in files:
        count = import_jsonl(engine, path)
        total += count
        print(f"导入 {path}: {count} 条")
    print(f"历史导入完成，共 {total} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())