# -*- coding: utf-8 -*-
"""dispatch_pg 派发构造单元测试：filters 类型契约（dict 透传 / QueryFilters 转 dict）。"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from app.agents.supervisor.dispatch import _filters_to_payload, dispatch_pg
from app.services.query.models import QueryFilters, RetrievalResult


class TestDispatchPgFilters(unittest.TestCase):
    """dispatch_pg 的 filters 载荷契约。

    背景：dispatch_pg 曾把 fast.filters（QueryFilters.to_dict() 产物，恒非空 dict）
    误当作 QueryFilters 调用 to_dict() 导致 AttributeError；本组用例锁定契约：
    pg_agent 任务上下文中的 filters 恒为 dict（pg_agent 入口 filters_from_dict 只吃 dict）。
    """

    def _run(self, fast=None, slots=None) -> dict:
        """调用 dispatch_pg 并捕获 pg_agent.run 收到的任务上下文。"""
        captured: dict = {}
        pg_agent = MagicMock()
        pg_agent.run.side_effect = lambda task: captured.update(task.context) or MagicMock()
        dispatch_pg(
            "测试问题", slots or {"count_question": False},
            fast, MagicMock(), pg_agent,
        )
        return captured

    def test_non_count_fast_filters_dict_passthrough(self) -> None:
        """非计数 + fast 预检命中：fast.filters 是 QueryFilters.to_dict() 产物（非空 dict），
        应原样透传为 dict，而不是调用 to_dict() 崩溃。"""
        fast = RetrievalResult(
            question="q", route="similar_cases",
            filters=QueryFilters(disasters=("暴雨",), regions=("山西",)).to_dict(),
        )
        captured = self._run(fast=fast, slots={"count_question": False})
        self.assertEqual(captured["count"], False)
        self.assertIsInstance(captured["filters"], dict)
        self.assertEqual(captured["filters"]["disasters"], ["暴雨"])
        self.assertEqual(captured["filters"]["regions"], ["山西"])

    def test_count_mode_filters_queryfilters_to_dict(self) -> None:
        """计数模式：槽位重建的 QueryFilters 转成完整 9 键 dict。"""
        captured = self._run(slots={
            "count_question": True,
            "disasters": ["暴雨"],
            "group_by": ["month"],
        })
        self.assertEqual(captured["count"], True)
        self.assertIsInstance(captured["filters"], dict)
        self.assertEqual(set(captured["filters"].keys()), {
            "disasters", "regions", "year", "start_date", "end_date",
            "start_month_day", "end_month_day", "primary_disaster_only", "metrics",
        })
        self.assertEqual(captured["filters"]["disasters"], ["暴雨"])
        self.assertEqual(captured["group_by"], ["month"])

    def test_non_count_no_fast_filters_none(self) -> None:
        """非计数且 fast 为空：filters 载荷为 None。"""
        captured = self._run(fast=None)
        self.assertIsNone(captured["filters"])

    def test_filters_to_payload_normalizes_both_shapes(self) -> None:
        """归一化函数：QueryFilters → to_dict；dict → 浅拷贝；None → None。"""
        qf = QueryFilters(disasters=("冰雹",))
        self.assertEqual(_filters_to_payload(qf)["disasters"], ["冰雹"])
        src = {"disasters": ["大风"]}
        out = _filters_to_payload(src)
        self.assertEqual(out["disasters"], ["大风"])
        # dict() 是浅拷贝：顶层是新 dict（可安全增删 key），内层 list 为共享引用。
        self.assertIsNot(out, src)
        out["extra"] = 1
        self.assertNotIn("extra", src)
        self.assertIsNone(_filters_to_payload(None))


if __name__ == "__main__":
    unittest.main()
