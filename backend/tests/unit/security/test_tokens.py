"""P1 访问令牌签发/校验单元测试。"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.security.tokens import AccessTokenService, InvalidAccessToken


class TestAccessTokenService(unittest.TestCase):
    """HS256 令牌签发、校验与过期。"""

    def setUp(self) -> None:
        """构造固定时钟的令牌服务。"""
        self.now = datetime(2026, 1, 1, tzinfo=UTC)
        self.service = AccessTokenService(
            secret="test-secret-0123456789abcdef0123456789",
            ttl_seconds=900,
            clock=lambda: self.now,
        )

    def test_issue_and_decode(self) -> None:
        """签发后可解码出用户、角色与有效期。"""
        token = self.service.issue("u-1", "user")
        claims = self.service.decode(token)
        self.assertEqual(claims["sub"], "u-1")
        self.assertEqual(claims["role"], "user")
        self.assertIn("jti", claims)

    def test_expired_token_rejected(self) -> None:
        """超过有效期后解码失败。"""
        token = self.service.issue("u-1", "user")
        self.now = self.now + timedelta(seconds=901)
        with self.assertRaises(InvalidAccessToken):
            self.service.decode(token)

    def test_tampered_token_rejected(self) -> None:
        """篡改载荷后签名校验失败。"""
        token = self.service.issue("u-1", "user")
        tampered = token[:-4] + "AAAA"
        with self.assertRaises(InvalidAccessToken):
            self.service.decode(tampered)

    def test_short_secret_rejected(self) -> None:
        """密钥长度不足 32 字符时构造失败。"""
        with self.assertRaises(ValueError):
            AccessTokenService(secret="short")


class TestPasswords(unittest.TestCase):
    """Argon2id 密码哈希与校验。"""

    def test_hash_and_verify(self) -> None:
        """哈希后可正确校验，错误密码返回 False。"""
        from app.security.passwords import hash_password, verify_password

        hashed = hash_password("abc12345")
        self.assertTrue(hashed.startswith("$argon2id$"))
        self.assertTrue(verify_password(hashed, "abc12345"))
        self.assertFalse(verify_password(hashed, "wrongpass1"))
        self.assertFalse(verify_password("", "abc12345"))

    def test_same_password_different_hash(self) -> None:
        """相同密码两次哈希结果不同（随机盐）。"""
        from app.security.passwords import hash_password

        self.assertNotEqual(hash_password("abc12345"), hash_password("abc12345"))


if __name__ == "__main__":
    unittest.main()
