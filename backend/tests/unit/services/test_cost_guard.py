"""成本配额守卫测试（阶段5）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.query.cost_guard import CostGuard, CostQuotaExceeded

from backend.tests.unit.security._fake_redis import FakeRedis


class CostGuardTest(unittest.TestCase):
    """每日 token 配额：超限按 reject 抛异常 / downgrade 放行。"""

    def test_under_quota_allowed(self) -> None:
        """未超限时 check_quota 放行且带用量。"""
        guard = CostGuard(FakeRedis(), daily_quota=100)
        result = guard.check_quota("u-1")
        self.assertFalse(result["over_limit"])
        self.assertEqual(result["limit"], 100)

    def test_over_quota_reject(self) -> None:
        """reject 模式超限抛 CostQuotaExceeded。"""
        redis = FakeRedis()
        guard = CostGuard(redis, daily_quota=1, over_limit_action="reject")
        guard.record_usage("u-1", input_tokens=5, output_tokens=0)
        with self.assertRaises(CostQuotaExceeded):
            guard.check_quota("u-1")

    def test_over_quota_downgrade(self) -> None:
        """downgrade 模式超限仍放行并标记降级。"""
        redis = FakeRedis()
        guard = CostGuard(redis, daily_quota=1, over_limit_action="downgrade")
        guard.record_usage("u-1", input_tokens=5, output_tokens=0)
        result = guard.check_quota("u-1")
        self.assertTrue(result["over_limit"])
        self.assertTrue(result["downgrade"])

    def test_record_usage_and_usage_today(self) -> None:
        """record_usage 累加后 usage_today 可见。"""
        redis = FakeRedis()
        guard = CostGuard(redis, daily_quota=1000)
        guard.record_usage("u-1", input_tokens=10, output_tokens=5)
        self.assertEqual(guard.usage_today("u-1"), 15)


if __name__ == "__main__":
    unittest.main()
