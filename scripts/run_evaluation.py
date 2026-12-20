"""便捷运行黄金评测并输出 JSON 与 Markdown 报告。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from evals.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
