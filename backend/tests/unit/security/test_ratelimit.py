"""限流器测试（阶段5）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.security.ratelimit import RateLimitExceeded, RateLimiter

from backend.tests.unit.security._fake_redis import FakeRedis


class RateLimiterTest(unittest.TestCase):
    """固定窗口限流应在超限时抛异常。"""

    def test_allow_until_limit(self) -> None:
        """前 limit 次放行，第 limit+1 次拒绝。"""
        limiter = RateLimiter(FakeRedis(), limit_per_minute=3)
        for _ in range(3):
            result = limiter.check("u-1")
            self.assertTrue(result["allowed"])
        with self.assertRaises(RateLimitExceeded):
            limiter.check("u-1")

    def test_different_users_independent(self) -> None:
        """不同用户配额互不影响。"""
        limiter = RateLimiter(FakeRedis(), limit_per_minute=1)
        limiter.check("u-1")
        self.assertTrue(limiter.check("u-2")["allowed"])

    def test_disabled_passes(self) -> None:
        """关闭限流时始终放行。"""
        limiter = RateLimiter(FakeRedis(), limit_per_minute=1, enabled=False)
        for _ in range(5):
            self.assertTrue(limiter.check("u-1")["allowed"])


if __name__ == "__main__":
    unittest.main()
