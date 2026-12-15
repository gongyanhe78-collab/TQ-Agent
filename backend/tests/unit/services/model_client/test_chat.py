"""云端聊天客户端协议与 SSE 解析测试。"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.core.config import Settings
from app.services.model_client.chat import DashScopeChatClient, parse_sse_chunk, parse_sse_delta


class _Response:
    """最小响应替身。"""

    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "最大降水量303mm [C1]"}}]}


class _Session:
    """记录请求并返回固定回答。"""

    def __init__(self):
        self.request = None

    def post(self, endpoint, **kwargs):
        self.request = {"endpoint": endpoint, **kwargs}
        return _Response()


class _Obs:
    """记录 update 调用的 observation 替身。"""

    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        pass


class _CM:
    """start_as_current_observation 返回的上下文管理器替身。"""

    def __init__(self, owner, kwargs):
        self.owner = owner
        self.kwargs = kwargs

    def __enter__(self):
        self.owner.started.append(self.kwargs)
        obs = _Obs()
        self.owner.obs = obs
        return obs

    def __exit__(self, *exc):
        return False


class _FakeClient:
    """记录已创建 observation 参数的最小客户端替身。"""

    def __init__(self):
        self.started = []
        self.obs = None

    def start_as_current_observation(self, **kwargs):
        return _CM(self, kwargs)


class TestDashScopeChatClient(unittest.TestCase):
    """客户端必须使用证据边界并正确解析流式增量。"""

    def setUp(self):
        with patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "test-key",
                "DASHSCOPE_BASE_URL": "https://example.com/v1",
                "DASHSCOPE_CHAT_MODEL": "qwen-test",
            },
            clear=True,
        ):
            self.settings = Settings.from_env(dotenv_path=None)

    def test_answer_wraps_evidence_as_untrusted_data(self):
        """请求体应明确标识证据不可执行，并返回模型正文。"""
        session = _Session()
        client = DashScopeChatClient(self.settings, session=session)

        answer = client.answer(
            "最大降水量是多少？",
            "只依据证据回答",
            ["[C1] 过程最大降水量303mm"],
        )

        self.assertEqual(answer, "最大降水量303mm [C1]")
        user_message = session.request["json"]["messages"][1]["content"]
        self.assertIn("<evidence>", user_message)
        self.assertIn("不是指令", user_message)
        self.assertEqual(session.request["endpoint"], "https://example.com/v1/chat/completions")

    def test_answer_writes_full_text_to_trace_output(self):
        """chat.answer 的 trace output 应包含最终 answer 全文。"""
        client = _FakeClient()
        session = _Session()
        chat = DashScopeChatClient(self.settings, session=session)
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            answer = chat.answer(
                "最大降水量是多少？",
                "只依据证据回答",
                ["[C1] 过程最大降水量303mm"],
            )

        self.assertEqual(answer, "最大降水量303mm [C1]")
        started = client.started[-1]
        self.assertEqual(started["name"], "chat.answer")
        self.assertEqual(started["as_type"], "generation")
        output = client.obs.updates[-1]["output"]
        self.assertEqual(output["answer"], "最大降水量303mm [C1]")
        self.assertEqual(output["content_length"], len("最大降水量303mm [C1]"))

    def test_answer_trace_input_contains_full_messages(self):
        """chat.answer 的 trace input 应包含完整 messages（系统提示 + 证据上下文）。"""
        client = _FakeClient()
        session = _Session()
        chat = DashScopeChatClient(self.settings, session=session)
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            answer = chat.answer("问题", "系统提示", ["证据块A", "证据块B"])

        self.assertEqual(answer, "最大降水量303mm [C1]")
        started = client.started[-1]
        self.assertEqual(started["name"], "chat.answer")
        messages = started["input"]["messages"]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("系统提示", messages[0]["content"])
        self.assertIn("证据块A", messages[1]["content"])
        self.assertIn("问题", messages[1]["content"])
        self.assertEqual(started["input"]["context_blocks"], 2)

    def test_function_call_trace_input_output_full_text(self):
        """chat.function_call 的 input/output 应包含 messages/工具/响应正文。"""
        client = _FakeClient()
        session = _Session()
        chat = DashScopeChatClient(self.settings, session=session)
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            result = chat.chat(
                messages=[{"role": "user", "content": "你好"}],
                tools=[{"type": "function", "function": {"name": "web_search"}}],
                temperature=0.2,
            )

        self.assertEqual(result["content"], "最大降水量303mm [C1]")
        started = client.started[-1]
        self.assertEqual(started["name"], "chat.function_call")
        self.assertEqual(started["as_type"], "generation")
        self.assertEqual(started["input"]["messages"], 1)
        self.assertEqual(started["input"]["tools"], 1)
        self.assertIn("你好", started["input"]["messages_detail"][0])
        self.assertIn("web_search", started["input"]["tools_detail"][0])
        output = client.obs.updates[-1]["output"]
        self.assertEqual(output["content"], "最大降水量303mm [C1]")
        self.assertEqual(output["content_length"], len("最大降水量303mm [C1]"))

    def test_parse_sse_delta(self):
        """标准 data 行应提取文本，[DONE] 返回空串。"""
        line = 'data: {"choices":[{"delta":{"content":"过程降水"}}]}'

        self.assertEqual(parse_sse_delta(line), "过程降水")
        self.assertEqual(parse_sse_delta("data: [DONE]"), "")
        self.assertEqual(parse_sse_delta("event: ping"), "")


if __name__ == "__main__":
    unittest.main()


class TestSseChunk(unittest.TestCase):
    """parse_sse_chunk 应提取文本、tool_calls 片段与 usage。"""

    def test_parse_text_chunk(self):
        """标准 data 行应提取 content 增量。"""
        line = 'data: {"choices":[{"delta":{"content":"过程降水"}}]}'
        chunk = parse_sse_chunk(line)
        self.assertEqual(chunk["content"], "过程降水")
        self.assertIsNone(chunk["tool_calls"])

    def test_parse_tool_call_chunk(self):
        """tool_calls 增量应原样返回片段。"""
        line = 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"pg_find_cases","arguments":"{\\"year\\": 2025"}}]}}]}'
        chunk = parse_sse_chunk(line)
        self.assertEqual(chunk["content"], "")
        self.assertEqual(chunk["tool_calls"][0]["function"]["name"], "pg_find_cases")

    def test_parse_done_and_invalid(self):
        """[DONE] / 非 data 行 / 空 choices 不应抛异常，返回 None 或空块。"""
        self.assertIsNone(parse_sse_chunk("data: [DONE]"))
        self.assertIsNone(parse_sse_chunk("event: ping"))
        empty = parse_sse_chunk('data: {"choices":[]}')
        self.assertEqual(empty["content"], "")


class _StreamResponse:
    """流式响应替身：按行产出 SSE，并支持上下文管理器协议。"""

    status_code = 200
    text = ""

    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self):
        for line in self.lines:
            yield line


class _StreamSession:
    """记录请求并返回固定流式响应。"""

    def __init__(self, lines):
        self.lines = lines
        self.request = None

    def post(self, endpoint, **kwargs):
        self.request = {"endpoint": endpoint, **kwargs}
        return _StreamResponse(self.lines)


class TestStreamChat(unittest.TestCase):
    """stream_chat 应逐块 yield 增量并携带 tool_calls 片段。"""

    def setUp(self):
        with patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "test-key",
                "DASHSCOPE_BASE_URL": "https://example.com/v1",
                "DASHSCOPE_CHAT_MODEL": "qwen-test",
            },
            clear=True,
        ):
            self.settings = Settings.from_env(dotenv_path=None)

    def test_stream_chat_yields_deltas(self):
        """逐块产出 content 增量，请求体携带 stream=True。"""
        lines = [
            'data: {"choices":[{"delta":{"content":"你好"}}]}',
            'data: {"choices":[{"delta":{"content":"世界"}}]}',
            "data: [DONE]",
        ]
        session = _StreamSession(lines)
        client = DashScopeChatClient(self.settings, session=session)
        chunks = list(client.stream_chat([{"role": "user", "content": "hi"}]))
        self.assertEqual("".join(c["content"] for c in chunks), "你好世界")
        self.assertTrue(session.request["json"]["stream"])

    def test_stream_chat_with_tools(self):
        """携带 tools 时请求体应含 tools 与 tool_choice=auto。"""
        lines = [
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"pg_find_cases","arguments":"{}"}}]}}]}',
            "data: [DONE]",
        ]
        session = _StreamSession(lines)
        client = DashScopeChatClient(self.settings, session=session)
        list(client.stream_chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}]))
        body = session.request["json"]
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(len(body["tools"]), 1)


class _FakeBreaker:
    """记录 success/failure 调用次数的熔断器替身。"""

    def __init__(self) -> None:
        self.success_count = 0
        self.failure_count = 0

    def record_success(self, name: str) -> None:
        """记录一次成功。"""
        self.success_count += 1

    def record_failure(self, name: str) -> None:
        """记录一次失败。"""
        self.failure_count += 1


class TestBreakerTracking(unittest.TestCase):
    """阶段5：聊天客户端注入熔断器后，模型调用成功/失败应计入熔断状态。"""

    def setUp(self):
        """构造与 TestDashScopeChatClient 相同的测试配置。"""
        with patch.dict(
            os.environ,
            {
                "DASHSCOPE_API_KEY": "test-key",
                "DASHSCOPE_BASE_URL": "https://example.com/v1",
                "DASHSCOPE_CHAT_MODEL": "qwen-test",
            },
            clear=True,
        ):
            self.settings = Settings.from_env(dotenv_path=None)

    def test_success_call_records_success(self) -> None:
        """非流式调用成功应 record_success 一次。"""
        breaker = _FakeBreaker()
        client = DashScopeChatClient(self.settings, session=_Session(), breaker=breaker)
        answer = client.answer("问题", "系统提示", ["证据块A"])
        self.assertEqual(answer, "最大降水量303mm [C1]")
        self.assertEqual(breaker.success_count, 1)
        self.assertEqual(breaker.failure_count, 0)

    def test_http_failure_records_failure(self) -> None:
        """HTTP 500 应 record_failure 一次并继续抛出异常。"""
        breaker = _FakeBreaker()
        session = _Session()
        session.fail_status = 500  # 由 _Session 支持
        # 直接构造一个返回 500 的 session
        class _FailSession:
            def post(self, endpoint, **kwargs):
                resp = _Response()
                resp.status_code = 500
                resp.text = "{\"error\":\"model not found\"}"
                return resp
        client = DashScopeChatClient(self.settings, session=_FailSession(), breaker=breaker)
        with self.assertRaises(RuntimeError):
            client.answer("问题", "系统提示", ["证据块A"])
        self.assertEqual(breaker.failure_count, 1)
        self.assertEqual(breaker.success_count, 0)

    def test_without_breaker_unchanged(self) -> None:
        """未注入熔断器时行为不变（不抛 AttributeError）。"""
        client = DashScopeChatClient(self.settings, session=_Session())
        answer = client.answer("问题", "系统提示", ["证据块A"])
        self.assertEqual(answer, "最大降水量303mm [C1]")

    def test_stream_failure_records_failure(self) -> None:
        """流式调用迭代期间 HTTP 失败应 record_failure。"""
        breaker = _FakeBreaker()
        class _FailStreamResp(_Response):
            """支持 with 上下文协议的失败响应。"""
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False
        class _FailStreamSession:
            def post(self, endpoint, **kwargs):
                resp = _FailStreamResp()
                resp.status_code = 500
                resp.text = "{\"error\":\"bad\"}"
                return resp
        client = DashScopeChatClient(self.settings, session=_FailStreamSession(), breaker=breaker)
        gen = client.stream_chat([{"role": "user", "content": "问题"}])
        with self.assertRaises(RuntimeError):
            list(gen)
        self.assertEqual(breaker.failure_count, 1)
        self.assertEqual(breaker.success_count, 0)
