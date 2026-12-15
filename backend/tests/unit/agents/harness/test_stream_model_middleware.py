"""主 Agent 图级模型流式中间件单元测试。"""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage

from app.agents.harness.dashscope_chat_model import DashScopeChatModel
from app.agents.harness.stream_model_middleware import (
    StreamModelMiddleware,
    stream_emit,
)


class FakeStreamingClient:
    """按预置块返回流式内容，用于验证中间件真实消费模型流。"""

    def __init__(self, chunks: list[dict], error_after: int | None = None) -> None:
        """
        参数说明：
            chunks: 依次返回的 OpenAI 兼容流式块。
            error_after: 产出指定数量块后抛错；None 表示不抛错。
        """
        self.chunks = chunks
        self.error_after = error_after
        self.stream_calls = 0

    def stream_chat(self, messages, tools=None, temperature=0.1, model=None, **kwargs):
        """产出预置块，并支持在固定位置模拟网络中断。"""
        self.stream_calls += 1
        for index, chunk in enumerate(self.chunks):
            if self.error_after is not None and index >= self.error_after:
                raise RuntimeError("stream interrupted")
            yield chunk
        if self.error_after is not None and self.error_after <= len(self.chunks):
            raise RuntimeError("stream interrupted")


def _request(model: DashScopeChatModel, *, response_format=None) -> ModelRequest:
    """构造主 Agent 模型请求，隔离 langgraph 运行态。"""
    return ModelRequest(
        model=model,
        messages=[HumanMessage(content="请分析")],
        system_message=None,
        tools=[],
        tool_choice=None,
        response_format=response_format,
        state={},
        runtime=None,
    )


def _fallback_handler(_request):
    """返回非流式黄金结果，证明降级路径仍使用框架原执行体。"""
    return ModelResponse(result=[AIMessage(content="非流式回退")])


class StreamModelMiddlewareTest(unittest.TestCase):
    """中间件应流式转发最终正文，同时向图返回完整 AIMessage。"""

    def test_final_answer_streams_and_returns_complete_message(self) -> None:
        """核心回归：长回答必须在模型流结束前持续 emit，且文本不丢不重。"""
        client = FakeStreamingClient([
            {"content": "这是", "tool_calls": None},
            {"content": "一段需要", "tool_calls": None},
            {"content": "持续流式输出的最终结论。", "tool_calls": None},
        ])
        middleware = StreamModelMiddleware(commit_threshold=4)
        received: list[str] = []

        with stream_emit(received.append):
            response = middleware.wrap_model_call(
                _request(DashScopeChatModel(client=client)),
                _fallback_handler,
            )

        self.assertEqual("".join(received), "这是一段需要持续流式输出的最终结论。")
        self.assertGreaterEqual(len(received), 2)
        self.assertEqual(
            response.result[0].content,
            "这是一段需要持续流式输出的最终结论。",
        )

    def test_tool_call_round_does_not_emit_text(self) -> None:
        """工具轮即使夹带正文，也不得污染最终回答；tool_calls 必须完整返回图中。"""
        client = FakeStreamingClient([
            {"content": "我先查一下。", "tool_calls": None},
            {
                "content": "",
                "tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "function": {
                        "name": "pg_find_cases",
                        "arguments": '{"year":2025}',
                    },
                }],
            },
        ])
        middleware = StreamModelMiddleware(commit_threshold=24)
        received: list[str] = []

        with stream_emit(received.append):
            response = middleware.wrap_model_call(
                _request(DashScopeChatModel(client=client)),
                _fallback_handler,
            )

        self.assertEqual(received, [])
        message = response.result[0]
        self.assertEqual(message.tool_calls[0]["name"], "pg_find_cases")
        self.assertEqual(message.tool_calls[0]["args"], {"year": 2025})

    def test_without_emit_uses_original_handler(self) -> None:
        """非流式请求不应改写框架原执行路径，也不应发起流式网络调用。"""
        client = FakeStreamingClient([{"content": "不应被调用", "tool_calls": None}])
        middleware = StreamModelMiddleware()

        response = middleware.wrap_model_call(
            _request(DashScopeChatModel(client=client)),
            _fallback_handler,
        )

        self.assertEqual(response.result[0].content, "非流式回退")
        self.assertEqual(client.stream_calls, 0)

    def test_response_format_uses_original_handler(self) -> None:
        """结构化输出请求必须保持非流式，避免破坏子 Agent response_format。"""
        client = FakeStreamingClient([{"content": "不应被调用", "tool_calls": None}])
        middleware = StreamModelMiddleware()
        received: list[str] = []

        with stream_emit(received.append):
            response = middleware.wrap_model_call(
                _request(DashScopeChatModel(client=client), response_format=object()),
                _fallback_handler,
            )

        self.assertEqual(response.result[0].content, "非流式回退")
        self.assertEqual(received, [])
        self.assertEqual(client.stream_calls, 0)

    def test_error_before_output_falls_back_to_handler(self) -> None:
        """首个内容块前失败时应回退原执行体，保持旧路径可用。"""
        client = FakeStreamingClient(
            [{"content": "永远不会到达", "tool_calls": None}],
            error_after=0,
        )
        middleware = StreamModelMiddleware()
        received: list[str] = []

        with stream_emit(received.append):
            response = middleware.wrap_model_call(
                _request(DashScopeChatModel(client=client)),
                _fallback_handler,
            )

        self.assertEqual(received, [])
        self.assertEqual(response.result[0].content, "非流式回退")

    def test_error_after_output_returns_accumulated_final_answer(self) -> None:
        """最终正文已开始输出后断流，应保留已生成内容而不是重复生成。"""
        client = FakeStreamingClient(
            [
                {"content": "已生成", "tool_calls": None},
                {"content": "的最终内容", "tool_calls": None},
            ],
            error_after=1,
        )
        middleware = StreamModelMiddleware(commit_threshold=2)
        received: list[str] = []

        with stream_emit(received.append):
            response = middleware.wrap_model_call(
                _request(DashScopeChatModel(client=client)),
                _fallback_handler,
            )

        self.assertEqual("".join(received), "已生成")
        self.assertEqual(response.result[0].content, "已生成")

    def test_error_during_tool_round_is_not_swallowed(self) -> None:
        """残缺工具调用不能伪装成最终回答，必须让 Deep 路径进入既有降级。"""
        client = FakeStreamingClient(
            [{
                "content": "",
                "tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "function": {
                        "name": "pg_find_cases",
                        "arguments": '{"year":2025}',
                    },
                }],
            }],
            error_after=1,
        )
        middleware = StreamModelMiddleware()

        with stream_emit(lambda _text: None):
            with self.assertRaises(RuntimeError):
                middleware.wrap_model_call(
                    _request(DashScopeChatModel(client=client)),
                    _fallback_handler,
                )

    def test_async_path_streams_and_returns_complete_message(self) -> None:
        """异步图调用应走 awrap_model_call，并保持同样文本契约。"""
        client = FakeStreamingClient([
            {"content": "异步", "tool_calls": None},
            {"content": "流式回答", "tool_calls": None},
        ])
        middleware = StreamModelMiddleware(commit_threshold=2)
        received: list[str] = []

        async def run():
            """在独立事件循环执行异步中间件。"""
            async def fallback(_request):
                return ModelResponse(result=[AIMessage(content="非流式回退")])

            with stream_emit(received.append):
                return await middleware.awrap_model_call(
                    _request(DashScopeChatModel(client=client)),
                    fallback,
                )

        response = asyncio.run(run())
        self.assertEqual("".join(received), "异步流式回答")
        self.assertEqual(response.result[0].content, "异步流式回答")


if __name__ == "__main__":
    unittest.main()
