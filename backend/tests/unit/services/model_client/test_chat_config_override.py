"""对话客户端灰度覆盖测试（阶段8）：请求级模型解析、显式覆盖优先、变体指标与 Langfuse 元数据。"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.core.config import Settings
from app.core.config_ctx import set_model_resolution
from app.core.langfuse import attach_request_config
from app.observability.metrics import record_model_variant, render_metrics, reset_metrics
from app.services.model_client.chat import DashScopeChatClient


class _Response:
    """最小响应替身。"""

    status_code = 200

    def json(self):
        return {"choices": [{"message": {"content": "ok"}}]}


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
        self.metadata = {}

    def update(self, **kwargs):
        self.updates.append(kwargs)


def _make_client() -> tuple[DashScopeChatClient, _Session]:
    """构造带假 session 的客户端。"""
    with patch.dict(
        os.environ,
        {
            "DASHSCOPE_API_KEY": "test-key",
            "DASHSCOPE_BASE_URL": "https://example.com/v1",
            "DASHSCOPE_CHAT_MODEL": "qwen-base",
        },
        clear=True,
    ):
        settings = Settings.from_env(dotenv_path=None)
        session = _Session()
        client = DashScopeChatClient(settings, session=session)
        return client, session


class TestChatConfigOverride(unittest.TestCase):
    """对话客户端灰度解析与元数据测试。"""

    def setUp(self) -> None:
        """清空请求上下文与指标。"""
        set_model_resolution(None)
        reset_metrics()

    def tearDown(self) -> None:
        """清空请求上下文。"""
        set_model_resolution(None)

    def test_chat_uses_request_gray_model(self) -> None:
        """请求级灰度解析后 chat() 请求体使用灰度模型。"""
        client, session = _make_client()
        set_model_resolution({
            "model": "qwen3.8-flash",
            "variant": "v2",
            "config_version": 3,
            "key": "dashscope_chat_model",
        })
        client.chat([{"role": "user", "content": "hi"}], model=None)
        self.assertEqual(session.request["json"]["model"], "qwen3.8-flash")

    def test_explicit_model_wins_over_gray(self) -> None:
        """显式模型覆盖（主 Agent supervisor 模型）优先于灰度。"""
        client, session = _make_client()
        set_model_resolution({"model": "qwen3.8-flash", "variant": "v2", "config_version": 1})
        client.chat([{"role": "user", "content": "hi"}], model="supervisor-model")
        self.assertEqual(session.request["json"]["model"], "supervisor-model")

    def test_default_without_context(self) -> None:
        """无请求上下文时回退静态默认模型。"""
        client, session = _make_client()
        client.chat([{"role": "user", "content": "hi"}], model=None)
        self.assertEqual(session.request["json"]["model"], "qwen-base")

    def test_resolve_chat_model(self) -> None:
        """_resolve_chat_model 优先级：覆盖 > 灰度 > 静态默认。"""
        client, _ = _make_client()
        self.assertEqual(client._resolve_chat_model(), "qwen-base")
        self.assertEqual(client._resolve_chat_model("explicit"), "explicit")
        set_model_resolution({"model": "gray-model", "variant": "v1", "config_version": 2})
        self.assertEqual(client._resolve_chat_model(), "gray-model")

    def test_attach_request_config_merges_metadata(self) -> None:
        """attach_request_config 把 model_variant/config_version 合并进 observation metadata。"""
        obs = _Obs()
        set_model_resolution({
            "model": "qwen3.8-flash",
            "variant": "v2",
            "config_version": 5,
        })
        attach_request_config(obs)
        self.assertEqual(len(obs.updates), 1)
        metadata = obs.updates[0]["metadata"]
        self.assertEqual(metadata["model_variant"], "v2")
        self.assertEqual(metadata["config_version"], 5)

    def test_attach_request_config_noop_without_context(self) -> None:
        """无请求上下文时不写元数据。"""
        obs = _Obs()
        attach_request_config(obs)
        self.assertEqual(obs.updates, [])

    def test_record_model_variant_metric(self) -> None:
        """record_model_variant 写入可被 Grafana 过滤的按模型计数指标。"""
        record_model_variant("chat", "qwen3.8-flash")
        text = render_metrics()
        self.assertIn("app_model_variant_calls_total", text)
        self.assertIn('model="qwen38_flash"', text)

    # ---------- P1：主 Agent（supervisor）灰度 ----------

    def test_resolve_supervisor_role_uses_supervisor_slot(self) -> None:
        """role=supervisor 读取 supervisor 槽位灰度，chat 槽位不影响主 Agent。"""
        client, _ = _make_client()
        set_model_resolution({
            "chat": {"model": "chat-gray", "variant": "v1", "config_version": 1, "key": "dashscope_chat_model"},
            "supervisor": {"model": "sup-gray", "variant": "v2", "config_version": 2, "key": "dashscope_supervisor_model"},
        })
        self.assertEqual(client._resolve_chat_model(role="supervisor"), "sup-gray")
        self.assertEqual(client._resolve_chat_model(role="chat"), "chat-gray")

    def test_supervisor_fallback_to_static_default(self) -> None:
        """无灰度配置时 role=supervisor 回退静态 dashscope_supervisor_model。"""
        client, _ = _make_client()
        self.assertEqual(client._resolve_chat_model(role="supervisor"), "qwen3.8-flash")
        self.assertEqual(client._resolve_chat_model(role="chat"), "qwen-base")

    def test_chat_with_role_supervisor_uses_supervisor_gray(self) -> None:
        """chat(role=supervisor) 请求体使用 supervisor 槽位灰度模型。"""
        client, session = _make_client()
        set_model_resolution({
            "chat": {"model": "chat-gray", "variant": "v1", "config_version": 1, "key": "dashscope_chat_model"},
            "supervisor": {"model": "sup-gray", "variant": "v2", "config_version": 2, "key": "dashscope_supervisor_model"},
        })
        client.chat([{"role": "user", "content": "hi"}], model=None, role="supervisor")
        self.assertEqual(session.request["json"]["model"], "sup-gray")

    def test_attach_request_config_supervisor_metadata(self) -> None:
        """supervisor 槽位写入独立元数据键，chat 槽位沿用旧键。"""
        obs = _Obs()
        set_model_resolution({
            "chat": {"model": "chat-gray", "variant": "cv1", "config_version": 1, "key": "dashscope_chat_model"},
            "supervisor": {"model": "sup-gray", "variant": "sv2", "config_version": 5, "key": "dashscope_supervisor_model"},
        })
        attach_request_config(obs)
        self.assertEqual(len(obs.updates), 1)
        metadata = obs.updates[0]["metadata"]
        self.assertEqual(metadata["model_variant"], "cv1")
        self.assertEqual(metadata["config_version"], 1)
        self.assertEqual(metadata["supervisor_model_variant"], "sv2")
        self.assertEqual(metadata["supervisor_config_version"], 5)


if __name__ == "__main__":
    unittest.main()