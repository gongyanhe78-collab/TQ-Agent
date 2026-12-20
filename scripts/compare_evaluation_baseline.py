"""基线对比脚本入口（薄封装）。

核心实现位于 backend/evals/gate.py，保留本脚本保证既有命令可用。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from evals.gate import (  # noqa: E402
    DEFAULT_BASELINE,
    compare,
    compare_baseline_main,
    load_summary,
)

__all__ = ["DEFAULT_BASELINE", "compare", "load_summary", "main"]


def main() -> int:
    """命令行入口（委托给 evals.gate）。"""
    return compare_baseline_main()


if __name__ == "__main__":
    raise SystemExit(main())
