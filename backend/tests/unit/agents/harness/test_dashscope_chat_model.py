"""DashScopeChatModel 工具调用单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.tools import tool


@tool
def fake_tool(x: int) -> str:
    """虚假工具（用于绑定测试）。"""
    return str(x)


from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from app.agents.harness.dashscope_chat_model import (
    DashScopeChatModel,
    _parse_tool_call,
    _to_openai_message,
)


class FakeChatClient:
    """模拟 DashScopeChatClient.chat() 的返回值。"""

    def __init__(self, content: str = "", tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls or []
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, temperature=0.1):
        """记录入参并返回预设结果。"""
        self.calls.append({"messages": messages, "tools": tools})
        return {"content": self.content, "tool_calls": self.tool_calls}


class BindToolsTest(unittest.TestCase):
    """bind_tools 应返回携带工具定义的模型副本。"""

    def test_bind_tools_returns_copy_with_tools(self):
        client = FakeChatClient()
        model = DashScopeChatModel(client=client)
        bound = model.bind_tools([fake_tool, fake_tool])
        self.assertIsNone(model.bound_tools)
        self.assertEqual(len(bound.bound_tools), 2)
        self.assertIsNot(bound, model)


class GenerateToolCallsTest(unittest.TestCase):
    """_generate 应解析模型返回的 tool_calls 并构造 langchain AIMessage。"""

    def test_generate_with_tool_calls(self):
        raw_calls = [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "pg_find_cases",
                    "arguments": '{"disasters": ["高温"]}',
                },
            }
        ]
        client = FakeChatClient(content="", tool_calls=raw_calls)
        model = DashScopeChatModel(client=client)
        bound = model.bind_tools([fake_tool])
        result = bound._generate([HumanMessage(content="问题")])
        message = result.generations[0].message
        self.assertIsInstance(message, AIMessage)
        self.assertEqual(message.tool_calls[0]["name"], "pg_find_cases")
        self.assertEqual(message.tool_calls[0]["args"], {"disasters": ["高温"]})
        self.assertEqual(message.tool_calls[0]["id"], "call-1")
        # 请求中应携带 tools 定义
        self.assertTrue(client.calls)
        self.assertIsNotNone(client.calls[0]["tools"])

    def test_generate_without_tools(self):
        client = FakeChatClient(content="回答文本")
        model = DashScopeChatModel(client=client)
        result = model._generate([HumanMessage(content="问题")])
        message = result.generations[0].message
        self.assertIsInstance(message, AIMessage)
        self.assertEqual(message.content, "回答文本")
        self.assertFalse(message.tool_calls)


class MessageConversionTest(unittest.TestCase):
    """langchain 消息到 OpenAI 格式的转换。"""

    def test_system_and_human(self):
        self.assertEqual(
            _to_openai_message(SystemMessage(content="系统")),
            {"role": "system", "content": "系统"},
        )
        self.assertEqual(
            _to_openai_message(HumanMessage(content="用户")),
            {"role": "user", "content": "用户"},
        )

    def test_ai_message_with_tool_calls(self):
        ai = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "milvus_search_chunks",
                    "args": {"question": "问题"},
                    "id": "call-x",
                }
            ],
        )
        converted = _to_openai_message(ai)
        self.assertEqual(converted["role"], "assistant")
        self.assertEqual(converted["tool_calls"][0]["function"]["name"], "milvus_search_chunks")
        self.assertIn("问题", converted["tool_calls"][0]["function"]["arguments"])

    def test_tool_message(self):
        tool = ToolMessage(content='{"cases": []}', tool_call_id="call-x")
        converted = _to_openai_message(tool)
        self.assertEqual(converted["role"], "tool")
        self.assertEqual(converted["tool_call_id"], "call-x")


class ParseToolCallTest(unittest.TestCase):
    """OpenAI 原始 tool_call 解析为 langchain ToolCall。"""

    def test_parse_tool_call(self):
        raw = {
            "id": "call-2",
            "type": "function",
            "function": {
                "name": "object_lookup_images",
                "arguments": '{"case_ids": ["a"]}',
            },
        }
        parsed = _parse_tool_call(raw)
        self.assertEqual(parsed["name"], "object_lookup_images")
        self.assertEqual(parsed["args"], {"case_ids": ["a"]})
        self.assertEqual(parsed["id"], "call-2")

    def test_parse_invalid_arguments(self):
        raw = {
            "id": "call-3",
            "function": {"name": "pg_find_cases", "arguments": "not-json"},
        }
        parsed = _parse_tool_call(raw)
        self.assertEqual(parsed["args"], {})


if __name__ == "__main__":
    unittest.main()
