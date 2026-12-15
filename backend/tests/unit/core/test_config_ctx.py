"""请求级模型灰度上下文双槽位测试（P1：主 Agent 灰度）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config_ctx import (
    current_model_resolution,
    current_model_resolution_for,
    set_model_resolution,
)


class ConfigCtxTestCase(unittest.TestCase):
    """双槽位 ContextVar 的读写与旧写法兼容测试。"""

    def setUp(self) -> None:
        """清空请求上下文。"""
        set_model_resolution(None)

    def tearDown(self) -> None:
        """清空请求上下文。"""
        set_model_resolution(None)

    def test_clear_returns_none(self) -> None:
        """未设置/清空时两个读取函数都返回 None。"""
        self.assertIsNone(current_model_resolution())
        self.assertIsNone(current_model_resolution_for("chat"))
        self.assertIsNone(current_model_resolution_for("supervisor"))

    def test_dual_slot_set_and_read(self) -> None:
        """双槽位写入后按角色独立读取。"""
        set_model_resolution({
            "chat": {"model": "chat-model", "variant": "v1", "config_version": 1, "key": "dashscope_chat_model"},
            "supervisor": {"model": "sup-model", "variant": "v2", "config_version": 2, "key": "dashscope_supervisor_model"},
        })
        chat = current_model_resolution_for("chat")
        self.assertEqual(chat["model"], "chat-model")
        sup = current_model_resolution_for("supervisor")
        self.assertEqual(sup["model"], "sup-model")
        # 兼容旧读取语义：current_model_resolution() 返回 chat 槽位。
        self.assertEqual(current_model_resolution()["model"], "chat-model")

    def test_legacy_single_slot_wrapped_as_chat(self) -> None:
        """旧单槽写法等价于只设置 chat 槽位，supervisor 槽位为 None。"""
        set_model_resolution({"model": "gray-model", "variant": "v1", "config_version": 3})
        self.assertEqual(current_model_resolution()["model"], "gray-model")
        self.assertEqual(current_model_resolution_for("chat")["model"], "gray-model")
        self.assertIsNone(current_model_resolution_for("supervisor"))

    def test_only_supervisor_slot(self) -> None:
        """只设置 supervisor 槽位时 chat 读取为 None。"""
        set_model_resolution({
            "supervisor": {"model": "sup-only", "variant": "v9", "config_version": 9, "key": "dashscope_supervisor_model"},
        })
        self.assertEqual(current_model_resolution_for("supervisor")["model"], "sup-only")
        self.assertIsNone(current_model_resolution_for("chat"))
        self.assertIsNone(current_model_resolution())


if __name__ == "__main__":
    unittest.main()
