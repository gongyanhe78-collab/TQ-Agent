#!/usr/bin/env python3
"""一次性迁移容器入口：执行 Alembic 数据库结构升级后退出。

在 risk-master-rebuild 的 migrate 服务中运行，失败时让 Compose 判定迁移失败，
从而阻止 api 服务启动（api 依赖 migrate 的 service_completed_successfully）。
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

LOGGER = logging.getLogger("risk-migrate")
# /app/docker/migrate_entrypoint.py -> /app -> /app/backend（alembic.ini 所在目录）
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"


def main() -> int:
    """升级数据库结构到最新版本。

    返回：
        0 表示成功；异常时向 Compose 传递非零退出码。
    """
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    LOGGER.info("执行 Alembic 升级到最新版本。")
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=BACKEND_DIR,
        env=env,
        check=True,
    )
    LOGGER.info("数据库结构升级完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
