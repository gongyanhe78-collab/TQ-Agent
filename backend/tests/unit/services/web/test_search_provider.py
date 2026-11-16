"""通用联网搜索供应商单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.web.search import DashScopeSearchProvider


class _Chat:
    """按顺序返回成功或异常。"""

    def __init__(self, outcomes: list[object]) -> None:
        """保存调用结果队列。"""
        self.outcomes = list(outcomes)
        self.calls: list[str] = []

    def answer_general(self, query: str) -> str:
        """记录查询并返回下一结果。"""
        self.calls.append(query)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return str(outcome)


class SearchProviderTest(unittest.TestCase):
    """通用搜索必须返回统一结构，并对临时错误受控重试一次。"""

    def test_search_returns_standard_result(self) -> None:
        """成功响应应包含 query、answer、provider 和时间。"""
        provider = DashScopeSearchProvider(_Chat(["南昌今日阴天，18℃。"]))

        result = provider.search("2026-11-16 南昌天气 实况")

        self.assertTrue(result["ok"])
        self.assertEqual(result["query"], "2026-11-16 南昌天气 实况")
        self.assertEqual(result["answer"], "南昌今日阴天，18℃。")
        self.assertEqual(result["provider"], "dashscope_web_search")
        self.assertFalse(result["metadata_available"])
        self.assertEqual(result["results"], [])
        self.assertTrue(result["searched_at"])

    def test_transient_error_retries_once(self) -> None:
        """第一次临时失败后只重试一次，并返回成功结果。"""
        chat = _Chat([RuntimeError("temporary"), "重庆今日多云，15℃。"])
        provider = DashScopeSearchProvider(chat, retry_delay=0)

        result = provider.search("2026-11-16 重庆天气 实况")

        self.assertTrue(result["ok"])
        self.assertEqual(len(chat.calls), 2)
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["answer"], "重庆今日多云，15℃。")

    def test_two_failures_return_retryable_error(self) -> None:
        """连续两次失败后不得继续重试。"""
        chat = _Chat([RuntimeError("down-1"), RuntimeError("down-2")])
        provider = DashScopeSearchProvider(chat, retry_delay=0)

        result = provider.search("今天重要科技新闻")

        self.assertFalse(result["ok"])
        self.assertEqual(result["error_type"], "search_failed")
        self.assertTrue(result["retryable"])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(len(chat.calls), 2)


if __name__ == "__main__":
    unittest.main()
