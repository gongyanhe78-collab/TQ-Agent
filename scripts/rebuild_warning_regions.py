"""重建 warning_region 物化表：全量重算预警区域解析结果。

用法：
    python scripts/rebuild_warning_regions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.config import Settings
from app.storage.postgres.warning_region_repository import rebuild_warning_regions


def main() -> None:
    """执行全量重建并打印统计。"""
    settings = Settings.from_env()
    result = rebuild_warning_regions(settings)
    print(f"预警总数: {result['total_warnings']}")
    print(f"写入关联: {result['linked_pairs']}")
    print(f"未解析市数: {result['skipped']}")


if __name__ == "__main__":
    main()
