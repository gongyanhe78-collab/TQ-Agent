"""RBAC 角色校验依赖测试（阶段4）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from fastapi import HTTPException

from app.security.rbac import (
    ROLE_ADMIN,
    ROLE_USER,
    require_role,
)


class RequireRoleTest(unittest.TestCase):
    """require_role 应放行管理员、拒绝普通用户。"""

    def test_admin_allowed(self) -> None:
        """admin 角色访问 admin 依赖应通过。"""
        checker = require_role(ROLE_ADMIN)
        user = {"user_id": "u-1", "username": "boss", "role": ROLE_ADMIN, "status": "active"}
        self.assertEqual(checker(user), user)

    def test_user_forbidden(self) -> None:
        """普通用户访问 admin 依赖应抛 403。"""
        checker = require_role(ROLE_ADMIN)
        user = {"user_id": "u-2", "username": "alice", "role": ROLE_USER, "status": "active"}
        with self.assertRaises(HTTPException) as ctx:
            checker(user)
        self.assertEqual(ctx.exception.status_code, 403)

    def test_missing_role_treated_as_user(self) -> None:
        """缺少 role 字段时按普通用户处理（拒绝 admin 接口）。"""
        checker = require_role(ROLE_ADMIN)
        user = {"user_id": "u-3", "username": "bob", "status": "active"}
        with self.assertRaises(HTTPException) as ctx:
            checker(user)
        self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
