"""内容安全测试（阶段6）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.security.content_safety import ContentBlockedError, ContentSafety


class ContentSafetyTest(unittest.TestCase):
    """输入拦截、输出打码与边界。"""

    def setUp(self) -> None:
        """构造启用且 action=reject 的实例。"""
        self.safety = ContentSafety(
            blocked_words=["法轮功", "台独"],
            masked_words=["傻逼"],
            enabled=True,
            action="reject",
        )

    def test_check_input_reject(self) -> None:
        """输入含 blocked 词时抛 ContentBlockedError。"""
        with self.assertRaises(ContentBlockedError):
            self.safety.check_input("如何传播法轮功思想")

    def test_check_input_pass(self) -> None:
        """正常气象问题放行。"""
        self.safety.check_input("2023年山西暴雨个例有哪些")
        self.assertTrue(True)

    def test_check_input_masked_not_rejected(self) -> None:
        """masked 词只打码不拦截（reject 只针对 blocked）。"""
        self.safety.check_input("这个回答真傻逼")
        self.assertTrue(True)

    def test_sanitize_output_masks(self) -> None:
        """输出中的 masked 词被打码为星号。"""
        result = self.safety.sanitize_output("你这个傻逼，胡说八道")
        self.assertNotIn("傻逼", result)
        self.assertIn("*", result)

    def test_sanitize_output_blocked_masks(self) -> None:
        """输出中的 blocked 词同样打码。"""
        result = self.safety.sanitize_output("提到法轮功相关内容")
        self.assertNotIn("法轮功", result)

    def test_disabled_passes(self) -> None:
        """关闭时直接放行。"""
        disabled = ContentSafety(enabled=False)
        disabled.check_input("法轮功")
        self.assertEqual(disabled.sanitize_output("法轮功"), "法轮功")

    def test_action_mask_does_not_raise(self) -> None:
        """action=mask 时输入命中不抛异常。"""
        mask_mode = ContentSafety(blocked_words=["台独"], action="mask")
        mask_mode.check_input("台独")
        self.assertTrue(True)


if __name__ == "__main__":
    unittest.main()
