"""图内取消中间件测试。"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.harness.cancellation import (
    CancellationMiddleware,
    CancelledByClientError,
    cancellation_scope,
)


class CancellationMiddlewareTest(unittest.TestCase):
    """客户端断开后，模型与工具边界必须停止。"""

    def test_model_call_is_blocked_when_cancelled(self) -> None:
        """取消事件已设置时不得进入 handler。"""
        event = threading.Event()
        event.set()
        middleware = CancellationMiddleware()
        called = []

        with cancellation_scope(event):
            with self.assertRaises(CancelledByClientError):
                middleware.wrap_model_call(
                    object(),
                    lambda _request: called.append(True),
                )

        self.assertEqual(called, [])

    def test_tool_call_is_blocked_when_cancelled(self) -> None:
        """取消事件已设置时不得执行后续工具。"""
        event = threading.Event()
        event.set()
        middleware = CancellationMiddleware()
        called = []

        with cancellation_scope(event):
            with self.assertRaises(CancelledByClientError):
                middleware.wrap_tool_call(
                    object(),
                    lambda _request: called.append(True),
                )
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
