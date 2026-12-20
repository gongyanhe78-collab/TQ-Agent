"""把首个注册用户提升为管理员（阶段4 RBAC 初始化）。

用法：
    python scripts/promote_first_user.py [--username admin] [--role admin]
默认把 users 表中 created_at 最早的用户提升为 admin，
避免"第一个用户无法成为管理员"的初始化死锁。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import Settings  # noqa: E402 - sys.path 初始化后导入
from app.db.base import create_db_engine  # noqa: E402 - sys.path 初始化后导入
from app.db.audit_repository import UserAdminRepository  # noqa: E402 - sys.path 初始化后导入


def main() -> int:
    """执行提升；成功返回 0。"""
    parser = argparse.ArgumentParser(description="提升首个用户为管理员")
    parser.add_argument("--role", default="admin", choices=["admin", "super_admin"])
    args = parser.parse_args()

    settings = Settings.from_env()
    engine = create_db_engine(settings)
    repo = UserAdminRepository(engine)
    users = repo.list_users(limit=1, offset=0)
    if not users.get("items"):
        print("当前没有用户，请先注册一个账号。")
        return 1
    first = users["items"][0]
    repo.update_role(first["user_id"], args.role)
    print(f"已将首个用户 {first['username']}（{first['user_id']}）提升为 {args.role}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
