"""联网搜索参数与开放域回答单元测试。"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.core.config import Settings
from app.services.model_client.chat import DashScopeChatClient


class _Response:
    """最小响应替身。"""

    status_code = 200
    text = ""

    def json(self):
        return {"choices": [{"message": {"content": "北京今日晴，气温 5~15℃。"}}]}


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


class _FakeClient:
    """记录已创建 observation 的最小客户端替身。"""

    def __init__(self):
        self.started = []
        self.obs_list = []

    def start_as_current_observation(self, **kwargs):
        class _CM:
            def __init__(self, owner, kwargs):
                self.owner = owner
                self.kwargs = kwargs

            def __enter__(self):
                self.owner.started.append(self.kwargs)
                obs = _Obs()
                self.owner.obs_list.append(obs)
                return obs

            def __exit__(self, *exc):
                return False

        return _CM(self, kwargs)


def _make_settings(forced: bool = True) -> Settings:
    """构造带联网搜索配置的测试 Settings。"""
    with patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "test-key",
            "DASHSCOPE_BASE_URL": "https://example.com/v1",
            "DASHSCOPE_CHAT_MODEL": "qwen-test",
            "DASHSCOPE_SUPERVISOR_MODEL": "qwen-supervisor",
            "WEB_SEARCH_ENABLED": "true",
            "WEB_SEARCH_FORCED": "true" if forced else "false",
        },
        clear=True,
    ):
        return Settings.from_env(dotenv_path=None)


class TestChatWebSearchParams(unittest.TestCase):
    """chat() 的 enable_search/forced_search 请求体。"""

    def test_enable_search_adds_body(self) -> None:
        session = _Session()
        client = DashScopeChatClient(_make_settings(), session=session)
        client.chat(
            [{"role": "user", "content": "今天北京天气怎么样"}],
            enable_search=True,
            forced_search=True,
        )
        body = session.request["json"]
        self.assertTrue(body["enable_search"])
        self.assertEqual(body["search_options"], {"forced_search": True})

    def test_disabled_search_omits_body(self) -> None:
        session = _Session()
        client = DashScopeChatClient(_make_settings(), session=session)
        client.chat([{"role": "user", "content": "hello"}])
        body = session.request["json"]
        self.assertNotIn("enable_search", body)
        self.assertNotIn("search_options", body)

    def test_forced_false_omits_search_options(self) -> None:
        session = _Session()
        client = DashScopeChatClient(_make_settings(forced=False), session=session)
        client.chat(
            [{"role": "user", "content": "q"}],
            enable_search=True,
            forced_search=False,
        )
        body = session.request["json"]
        self.assertTrue(body["enable_search"])
        self.assertNotIn("search_options", body)


class TestAnswerGeneral(unittest.TestCase):
    """answer_general：启用联网且不携带 KB 上下文。"""

    def test_answer_general_uses_web_search_without_kb_context(self) -> None:
        session = _Session()
        client = DashScopeChatClient(_make_settings(), session=session)
        answer = client.answer_general("今天北京天气怎么样")
        self.assertEqual(answer, "北京今日晴，气温 5~15℃。")
        body = session.request["json"]
        self.assertTrue(body["enable_search"])
        self.assertEqual(body["search_options"], {"forced_search": True})
        self.assertEqual(body["model"], "qwen-supervisor")
        messages = body["messages"]
        self.assertNotIn("<evidence>", messages[1]["content"])
        self.assertEqual(messages[1]["content"], "今天北京天气怎么样")

    def test_answer_general_trace_output(self) -> None:
        fake = _FakeClient()
        session = _Session()
        client = DashScopeChatClient(_make_settings(), session=session)
        with patch("app.core.langfuse.get_langfuse", return_value=fake):
            client.answer_general("今天北京天气怎么样")
        self.assertEqual(fake.started[0]["name"], "general_chat.answer")
        self.assertEqual(fake.started[0]["as_type"], "generation")
        output = fake.obs_list[0].updates[-1]["output"]
        self.assertTrue(output["web_search"])
        self.assertEqual(output["answer"], "北京今日晴，气温 5~15℃。")


if __name__ == "__main__":
    unittest.main()
