"""开放域通用联网主 Agent 的规划与搜索预算测试。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.harness.general_web_agent import (
    build_general_web_agent,
    build_general_web_tools,
)
from app.agents.harness.stream_model_middleware import stream_emit
from app.core.config import Settings


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


class _FakeClient:
    """按顺序返回工具调用与最终回答。"""

    def __init__(self, responses: list[dict]) -> None:
        """保存响应队列。"""
        self.responses = list(responses)

    def chat(self, messages=None, tools=None, temperature=0.1, model=None, **kwargs):
        """返回下一个预置响应。"""
        return self.responses.pop(0) if self.responses else {"content": "", "tool_calls": []}

    def stream_chat(self, messages, tools=None, temperature=0.1, model=None, **kwargs):
        """把预置响应转换为模型流。"""
        response = self.chat(messages=messages, tools=tools, model=model)
        content = str(response.get("content") or "")
        if content:
            yield {"content": content, "tool_calls": None}
        for index, item in enumerate(response.get("tool_calls") or []):
            yield {"content": "", "tool_calls": [{**item, "index": index}]}


class _Provider:
    """记录通用搜索查询并返回标准结果。"""

    def __init__(self) -> None:
        """初始化查询记录。"""
        self.queries: list[str] = []

    def search(self, query: str, *, freshness="auto", max_results=5) -> dict:
        """返回与查询对应的固定搜索结果。"""
        self.queries.append(query)
        city = "南昌" if "南昌" in query else "重庆" if "重庆" in query else "通用"
        return {
            "ok": True,
            "query": query,
            "provider": "fake",
            "searched_at": "2026-11-16T23:00:00+08:00",
            "metadata_available": True,
            "answer": f"{city}今日天气已查询。",
            "results": [{
                "title": f"{city}天气",
                "url": f"https://example.com/{city}",
                "snippet": f"{city}天气摘要",
                "published_at": "2026-11-16",
            }],
        }


def _tool_call(name: str, args: dict, call_id: str) -> dict:
    """构造 OpenAI 格式工具调用。"""
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


class GeneralWebAgentTest(unittest.TestCase):
    """开放域 Agent 只使用通用 web_search。"""

    def test_tool_boundary_only_exposes_generic_web_search(self) -> None:
        """不得再暴露天气或其他领域专用工具。"""
        tools = build_general_web_tools(
            _settings(),
            _FakeClient([]),
            provider=_Provider(),
        )
        self.assertEqual({item.name for item in tools}, {"web_search"})

    def test_comparison_plans_and_queries_each_target_separately(self) -> None:
        """多目标比较应先规划，再分别搜索南昌和重庆。"""
        provider = _Provider()
        client = _FakeClient([
            {
                "content": "",
                "tool_calls": [_tool_call("write_todos", {
                    "todos": [
                        {"content": "查询南昌天气", "status": "in_progress"},
                        {"content": "查询重庆天气", "status": "pending"},
                        {"content": "比较两地天气差异", "status": "pending"},
                    ],
                }, "todo-1")],
            },
            {
                "content": "",
                "tool_calls": [
                    _tool_call("web_search", {
                        "query": "2026-11-16 南昌天气 实况",
                    }, "search-1"),
                    _tool_call("web_search", {
                        "query": "2026-11-16 重庆天气 实况",
                    }, "search-2"),
                ],
            },
            {
                "content": "",
                "tool_calls": [_tool_call("write_todos", {
                    "todos": [
                        {"content": "查询南昌天气", "status": "completed"},
                        {"content": "查询重庆天气", "status": "completed"},
                        {"content": "比较两地天气差异", "status": "completed"},
                    ],
                }, "todo-2")],
            },
            {
                "content": "南昌和重庆均有搜索结果，可进行对比。",
                "tool_calls": [],
            },
        ])
        agent = build_general_web_agent(
            _settings(),
            client,
            provider=provider,
            max_searches=4,
        )
        emitted: list[str] = []

        with stream_emit(emitted.append):
            result = agent.invoke({
                "messages": [{
                    "role": "user",
                    "content": "今天南昌天气和重庆相比怎么样",
                }],
            })

        self.assertEqual(
            provider.queries,
            ["2026-11-16 南昌天气 实况", "2026-11-16 重庆天气 实况"],
        )
        self.assertIn("南昌和重庆均有搜索结果", "".join(emitted))
        todo_messages = [
            message
            for message in result["messages"]
            if getattr(message, "name", "") == "write_todos"
        ]
        self.assertEqual(len(todo_messages), 2)
        self.assertFalse(
            any("搜索次数" in str(message.content) for message in todo_messages)
        )

    def test_search_budget_resets_between_agent_invocations(self) -> None:
        """同一 Agent 连续两次请求都必须重新获得完整搜索预算。"""
        provider = _Provider()
        one_run = [
            {
                "content": "",
                "tool_calls": [
                    _tool_call("web_search", {"query": "查询一"}, "s1"),
                    _tool_call("web_search", {"query": "查询二"}, "s2"),
                ],
            },
            {"content": "第一轮完成。", "tool_calls": []},
        ]
        client = _FakeClient(one_run + [
            {
                "content": "",
                "tool_calls": [
                    _tool_call("web_search", {"query": "查询三"}, "s3"),
                    _tool_call("web_search", {"query": "查询四"}, "s4"),
                ],
            },
            {"content": "第二轮完成。", "tool_calls": []},
        ])
        agent = build_general_web_agent(
            _settings(),
            client,
            provider=provider,
            max_searches=2,
        )

        first = agent.invoke({"messages": [{"role": "user", "content": "第一轮"}]})
        second = agent.invoke({"messages": [{"role": "user", "content": "第二轮"}]})

        self.assertEqual(provider.queries, ["查询一", "查询二", "查询三", "查询四"])
        self.assertEqual(first["messages"][-1].content, "第一轮完成。")
        self.assertEqual(second["messages"][-1].content, "第二轮完成。")


if __name__ == "__main__":
    unittest.main()
