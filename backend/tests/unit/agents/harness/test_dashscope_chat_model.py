"""DashScopeChatModel 工具调用单元测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.tools import tool  # noqa: E402


@tool
def fake_tool(x: int) -> str:
    """虚假工具（用于绑定测试）。"""
    return str(x)


from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)  # noqa: E402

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
        self.stream_chunks: list[dict] | None = None

    def chat(self, messages, tools=None, temperature=0.1, model=None, role=None):
        """记录入参并返回预设结果。"""
        self.calls.append({"messages": messages, "tools": tools, "model": model, "role": role})
        return {"content": self.content, "tool_calls": self.tool_calls}

    def stream_chat(self, messages, tools=None, temperature=0.1, model=None, role=None):
        """模拟流式增量；未配置 stream_chunks 时单块返回全部内容。"""
        self.calls.append({"messages": messages, "tools": tools, "stream": True})
        if self.stream_chunks is not None:
            yield from self.stream_chunks
            return
        yield {"content": self.content, "tool_calls": None, "usage": None, "finish_reason": None}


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


class StreamTest(unittest.TestCase):
    """_stream 应逐块产出文本增量，并在 run_manager 触发 on_llm_new_token。"""

    def test_stream_yields_text_chunks(self):
        client = FakeChatClient(content="逐块回答")
        model = DashScopeChatModel(client=client)
        chunks = list(model._stream([HumanMessage(content="问题")]))
        text = "".join(chunk.message.content for chunk in chunks)
        self.assertEqual(text, "逐块回答")
        # 请求应带 stream=True 标记
        self.assertTrue(client.calls[-1]["stream"])

    def test_stream_calls_on_llm_new_token(self):
        client = FakeChatClient(content="流式")
        model = DashScopeChatModel(client=client)
        tokens: list[str] = []

        class _Manager:
            """最小 run_manager 桩：记录 on_llm_new_token 回调的 token。"""

            def on_llm_new_token(self, token, **kwargs):
                tokens.append(token)

        list(model._stream([HumanMessage(content="问题")], run_manager=_Manager()))
        self.assertEqual(tokens, ["流式"])


class UsageTelemetryTest(unittest.TestCase):
    """usage 埋点：_normalize_usage 双键归一化、_stream 末块携带 usage_metadata。"""

    def test_normalize_usage_adds_both_key_sets(self) -> None:
        """DashScope 原生键 → 同时补 OpenAI 标准键，保证 langfuse 各版本都能解析。"""
        from app.agents.harness.dashscope_chat_model import _normalize_usage

        normalized = _normalize_usage({"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
        self.assertEqual(normalized["input_tokens"], 10)
        self.assertEqual(normalized["output_tokens"], 5)
        self.assertEqual(normalized["prompt_tokens"], 10)
        self.assertEqual(normalized["completion_tokens"], 5)
        self.assertEqual(normalized["total_tokens"], 15)

    def test_normalize_usage_empty(self) -> None:
        """空 usage 返回含 0 的归一化键，不抛异常。"""
        from app.agents.harness.dashscope_chat_model import _normalize_usage

        normalized = _normalize_usage({})
        self.assertEqual(normalized["input_tokens"], 0)
        self.assertEqual(normalized["prompt_tokens"], 0)
        self.assertEqual(normalized["total_tokens"], 0)

    def test_stream_emits_final_chunk_with_usage_metadata(self) -> None:
        """流式末块携带 usage 时，补一个带 generation_info.usage_metadata 的收尾块。"""
        from langchain_core.outputs import ChatGenerationChunk

        client = FakeChatClient(content="流式回答")
        client.stream_chunks = [
            {"content": "流式回答", "tool_calls": None, "usage": None, "finish_reason": None},
            {"content": "", "tool_calls": None, "usage": {"input_tokens": 9, "output_tokens": 4, "total_tokens": 13}, "finish_reason": "stop"},
        ]
        model = DashScopeChatModel(client=client)
        chunks = list(model._stream([HumanMessage(content="问题")]))
        # 文本内容不被空块污染。
        text = "".join(chunk.message.content for chunk in chunks)
        self.assertEqual(text, "流式回答")
        # 最后一个块携带 usage_metadata（归一化后）。
        tail = [chunk for chunk in chunks if isinstance(chunk, ChatGenerationChunk)]
        final = tail[-1]
        self.assertIsNotNone(final.generation_info)
        usage = final.generation_info.get("usage_metadata") or {}
        self.assertEqual(usage.get("input_tokens"), 9)
        self.assertEqual(usage.get("prompt_tokens"), 9)
