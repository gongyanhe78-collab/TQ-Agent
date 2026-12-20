"""运行期冒烟评测脚本入口（薄封装）。

核心实现位于 backend/evals/runtime_smoke.py，保留本脚本保证既有命令可用。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from evals.runtime_smoke import (  # noqa: E402
    _any_hit,
    _citation_supported,
    evaluate_case,
    load_dataset,
    main,
    summarize,
)

__all__ = [
    "_any_hit",
    "_citation_supported",
    "evaluate_case",
    "load_dataset",
    "main",
    "summarize",
]

if __name__ == "__main__":
    raise SystemExit(main())
