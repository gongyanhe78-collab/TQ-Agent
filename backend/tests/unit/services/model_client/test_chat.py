"""云端聊天客户端协议与 SSE 解析测试。"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.core.config import Settings
from app.services.model_client.chat import DashScopeChatClient, parse_sse_delta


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

    def test_parse_sse_delta(self):
        """标准 data 行应提取文本，[DONE] 返回空串。"""
        line = 'data: {"choices":[{"delta":{"content":"过程降水"}}]}'

        self.assertEqual(parse_sse_delta(line), "过程降水")
        self.assertEqual(parse_sse_delta("data: [DONE]"), "")
        self.assertEqual(parse_sse_delta("event: ping"), "")


if __name__ == "__main__":
    unittest.main()