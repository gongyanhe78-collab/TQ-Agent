"""初始化 PostgreSQL、Milvus 与对象存储。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.storage.initializer import initialize_storage


def main() -> int:
    """执行三存储初始化并输出结果。"""
    result = initialize_storage()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
