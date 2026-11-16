"""P1 认证服务单元测试：注册/登录/刷新/登出与防重放（SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine

from app.db.base import Base
from app.db.repositories import AuthRepository
from app.security.tokens import AccessTokenService
from app.services.auth_service import AuthService, InvalidCredentials, UserAlreadyExists


class TestAuthService(unittest.TestCase):
    """账号生命周期与刷新令牌族轮换。"""

    def setUp(self) -> None:
        """构造 SQLite 引擎与认证服务（固定时钟）。"""
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        self.service = AuthService(
            repository=AuthRepository(self.engine),
            access_tokens=AccessTokenService(
                secret="test-secret-0123456789abcdef0123456789",
                ttl_seconds=900,
                clock=lambda: self.now,
            ),
            refresh_ttl=timedelta(days=7),
            clock=lambda: self.now,
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def test_register_login_me(self) -> None:
        """注册后可登录并读取当前用户，令牌不含密码哈希。"""
        self.service.register("alice", "abc12345")
        tokens = self.service.login("alice", "abc12345")
        self.assertNotIn("password_hash", tokens.user)
        me = self.service.get_current_user(tokens.access_token)
        self.assertEqual(me["username"], "alice")

    def test_duplicate_register(self) -> None:
        """重复用户名注册抛 UserAlreadyExists。"""
        self.service.register("alice", "abc12345")
        with self.assertRaises(UserAlreadyExists):
            self.service.register("alice", "abc12345")

    def test_wrong_password(self) -> None:
        """错误密码登录抛 InvalidCredentials。"""
        self.service.register("alice", "abc12345")
        with self.assertRaises(InvalidCredentials):
            self.service.login("alice", "wrongpass1")

    def test_refresh_rotation_and_replay_detection(self) -> None:
        """刷新令牌轮换；旧令牌复用触发整族撤销。"""
        self.service.register("alice", "abc12345")
        tokens = self.service.login("alice", "abc12345")
        old_refresh = tokens.refresh_token
        rotated = self.service.refresh(old_refresh)
        self.assertNotEqual(rotated.refresh_token, old_refresh)
        # 旧令牌复用 → 整族撤销，新令牌也失效。
        with self.assertRaises(InvalidCredentials):
            self.service.refresh(old_refresh)
        with self.assertRaises(InvalidCredentials):
            self.service.refresh(rotated.refresh_token)

    def test_logout_revokes_family(self) -> None:
        """登出撤销整个令牌族。"""
        self.service.register("alice", "abc12345")
        tokens = self.service.login("alice", "abc12345")
        self.service.logout(tokens.refresh_token)
        with self.assertRaises(InvalidCredentials):
            self.service.refresh(tokens.refresh_token)

    def test_register_validation(self) -> None:
        """弱密码/非法用户名被拒绝。"""
        from app.services.auth_service import InvalidRegistration

        with self.assertRaises(InvalidRegistration):
            self.service.register("alice", "short")
        with self.assertRaises(InvalidRegistration):
            self.service.register("alice", "abcdefgh")


if __name__ == "__main__":
    unittest.main()
