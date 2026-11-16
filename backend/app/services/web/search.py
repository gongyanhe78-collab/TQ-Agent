"""开放域通用联网搜索供应商。"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo


class SearchProvider(Protocol):
    """通用联网搜索供应商协议。"""

    def search(
        self,
        query: str,
        *,
        freshness: str = "auto",
        max_results: int = 5,
    ) -> dict[str, Any]:
        """执行一次独立查询并返回标准化结果。"""


class DashScopeSearchProvider:
    """使用模型内置联网搜索能力的通用供应商。

    参数说明：
        chat_client: 提供 answer_general() 的 DashScope 聊天客户端。
        retry_delay: 第一次临时失败后的重试等待秒数。
    """

    def __init__(self, chat_client: Any, retry_delay: float = 0.5) -> None:
        """保存模型客户端与重试等待时间。"""
        self.chat_client = chat_client
        self.retry_delay = max(0.0, float(retry_delay))

    def search(
        self,
        query: str,
        *,
        freshness: str = "auto",
        max_results: int = 5,
    ) -> dict[str, Any]:
        """执行通用联网搜索，临时失败时最多自动重试一次。

        参数说明：
            query: 单个原子查询，不是复合问题。
            freshness: 预留的新鲜度参数；当前供应商由查询文本表达时间范围。
            max_results: 预留的结果数量参数；当前兼容端点只返回摘要文本。
        返回：
            统一搜索结构；失败时 ok=False 并标记 retryable。
        """
        normalized = str(query or "").strip()
        if not normalized:
            return {
                "ok": False,
                "query": "",
                "provider": "dashscope_web_search",
                "error_type": "empty_query",
                "retryable": False,
                "results": [],
                "attempts": 0,
            }
        last_error: Exception | None = None
        for attempt in range(1, 3):
            try:
                answer = str(
                    self.chat_client.answer_general(normalized) or ""
                ).strip()
                if not answer:
                    return {
                        "ok": False,
                        "query": normalized,
                        "provider": "dashscope_web_search",
                        "searched_at": _now_iso(),
                        "metadata_available": False,
                        "error_type": "empty_result",
                        "retryable": False,
                        "answer": "",
                        "results": [],
                        "attempts": attempt,
                    }
                return {
                    "ok": True,
                    "query": normalized,
                    "provider": "dashscope_web_search",
                    "searched_at": _now_iso(),
                    "metadata_available": False,
                    "answer": answer,
                    "results": [],
                    "attempts": attempt,
                }
            except Exception as exc:
                last_error = exc
                if attempt == 1 and self.retry_delay:
                    time.sleep(self.retry_delay)
        return {
            "ok": False,
            "query": normalized,
            "provider": "dashscope_web_search",
            "searched_at": _now_iso(),
            "metadata_available": False,
            "error_type": "search_failed",
            "error": f"{type(last_error).__name__}: {last_error}",
            "retryable": True,
            "answer": "",
            "results": [],
            "attempts": 2,
        }


def _now_iso() -> str:
    """返回上海时区的 ISO 时间。"""
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


__all__ = ["DashScopeSearchProvider", "SearchProvider"]
