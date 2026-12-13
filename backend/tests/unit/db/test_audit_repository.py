"""审计日志与用户管理仓储测试（阶段4，SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base
from app.db.audit_repository import AuditRepository, UserAdminRepository
from app.db.repositories import AuthRepository


def _now() -> datetime:
    """返回测试用 UTC 时间。"""
    return datetime.now(UTC)


class AuditRepositoryTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的审计与用户管理测试基类。"""

    def setUp(self) -> None:
        """重建内存表并准备一个普通用户。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.audit = AuditRepository(self.engine)
        self.users = UserAdminRepository(self.engine)
        self.auth = AuthRepository(self.engine)
        self.now = _now()
        self.user_id = "u-audit-1"
        self.auth.create_user(
            user_id=self.user_id,
            username="alice",
            password_hash="$argon2id$fake",
            role="user",
            now=self.now,
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def test_audit_add_and_search(self) -> None:
        """写入审计后可按 action/user_id 分页查询。"""
        self.audit.add(
            audit_id="a-1",
            user_id=self.user_id,
            action="login",
            request_id="req-1",
            ip="127.0.0.1",
            now=self.now,
        )
        result = self.audit.search(user_id=self.user_id, action="login")
        self.assertEqual(result["total"], 1)
        self.assertEqual(result["items"][0]["action"], "login")
        self.assertEqual(result["items"][0]["request_id"], "req-1")

    def test_audit_search_empty(self) -> None:
        """无匹配时 total 为 0。"""
        result = self.audit.search(action="delete_memory")
        self.assertEqual(result["total"], 0)
        self.assertEqual(result["items"], [])

    def test_user_admin_update_role_and_status(self) -> None:
        """管理员可改角色与状态，读取结果不含密码哈希。"""
        updated = self.users.update_role(self.user_id, "admin")
        self.assertEqual(updated["role"], "admin")
        self.assertNotIn("password_hash", updated)
        disabled = self.users.update_status(self.user_id, "disabled")
        self.assertEqual(disabled["status"], "disabled")

    def test_user_admin_list_and_missing(self) -> None:
        """用户列表可检索；不存在的用户返回 None。"""
        listing = self.users.list_users(keyword="alice")
        self.assertEqual(listing["total"], 1)
        self.assertIsNone(self.users.get_user("no-such-user"))
        self.assertIsNone(self.users.update_role("no-such-user", "admin"))


if __name__ == "__main__":
    unittest.main()
