"""门禁检查脚本入口（薄封装）。

核心实现位于 backend/evals/gate.py，保留本脚本保证既有命令可用。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from evals.gate import check_gate_main, check_report  # noqa: E402

__all__ = ["check_report", "main"]


def main() -> int:
    """命令行入口（委托给 evals.gate）。"""
    return check_gate_main()


if __name__ == "__main__":
    raise SystemExit(main())
