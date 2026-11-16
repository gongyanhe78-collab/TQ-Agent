"""便捷运行黄金评测并输出 JSON 与 Markdown 报告。"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 仓库根用于解析 backend 包，backend 目录用于解析 app 包，两者都需要。
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend.evals.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
