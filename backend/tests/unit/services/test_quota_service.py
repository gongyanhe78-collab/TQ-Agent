"""T08 配额状态聚合与阈值告警测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.cost.quota_service import QuotaService


class FakeCostGuard:
    """最小化的 CostGuard 替身（只实现 usage_today/daily_quota/over_limit_action）。"""

    def __init__(self, used: int, quota: int = 200000, action: str = "downgrade") -> None:
        self._used = used
        self.daily_quota = quota
        self.over_limit_action = action

    def usage_today(self, user_id: str) -> int:
        """返回预设的当日用量。"""
        return self._used


class FakeRepository:
    """记录告警写入的仓储替身。"""

    def __init__(self) -> None:
        self.alerts: list[dict] = []

    def add_quota_alert(self, **kwargs) -> None:
        """记录告警参数。"""
        self.alerts.append(kwargs)

    def summarize(self, query) -> dict:
        """返回空聚合结果。"""
        return {"total_tokens": 0, "total_cost": 0.0, "call_count": 0, "groups": []}

    def recent_alerts(self) -> list[dict]:
        """返回已记录的告警。"""
        return self.alerts


class QuotaServiceTest(unittest.TestCase):
    """配额状态计算与阈值触发。"""

    def test_quota_status_normal(self) -> None:
        """用量 50% 时剩余额度与比例正确。"""
        service = QuotaService(FakeCostGuard(100000, 200000), FakeRepository())
        status = service.quota_status("user-1")
        self.assertEqual(status.used_tokens, 100000)
        self.assertEqual(status.daily_quota, 200000)
        self.assertEqual(status.remaining_tokens, 100000)
        self.assertAlmostEqual(status.ratio, 0.5)
        self.assertFalse(status.over_limit)

    def test_quota_status_over_limit_reject(self) -> None:
        """超限且 action=reject 时 downgrade 应为 False。"""
        service = QuotaService(FakeCostGuard(200000, 200000, "reject"), FakeRepository())
        status = service.quota_status("user-1")
        self.assertTrue(status.over_limit)
        self.assertEqual(status.remaining_tokens, 0)
        self.assertFalse(status.downgrade)

    def test_quota_status_over_limit_downgrade(self) -> None:
        """超限且 action=downgrade 时 downgrade 应为 True。"""
        service = QuotaService(FakeCostGuard(200000, 200000, "downgrade"), FakeRepository())
        status = service.quota_status("user-1")
        self.assertTrue(status.over_limit)
        self.assertTrue(status.downgrade)

    def test_threshold_alert_fired_at_80_and_100(self) -> None:
        """用量超过 80% 与 100% 时应各写一条告警。"""
        repository = FakeRepository()
        service = QuotaService(FakeCostGuard(200000, 200000), repository)
        service.quota_status("user-1")
        thresholds = {int(alert["threshold"]) for alert in repository.alerts}
        self.assertIn(80, thresholds)
        self.assertIn(100, thresholds)

    def test_threshold_alert_not_fired_below_80(self) -> None:
        """用量低于 80% 时不应触发告警。"""
        repository = FakeRepository()
        service = QuotaService(FakeCostGuard(100000, 200000), repository)
        service.quota_status("user-1")
        self.assertEqual(repository.alerts, [])

    def test_my_usage_shape(self) -> None:
        """my_usage 载荷应包含 quota/today/trend。"""
        service = QuotaService(FakeCostGuard(50000), FakeRepository())
        payload = service.my_usage("user-1")
        self.assertIn("quota", payload)
        self.assertIn("today", payload)
        self.assertIn("trend", payload)
        self.assertEqual(payload["quota"]["used_tokens"], 50000)


if __name__ == "__main__":
    unittest.main()
