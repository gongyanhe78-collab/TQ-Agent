"""T09 请求观测上下文测试：作用域恢复、状态隔离与跨线程复制。"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.observability.context import (
    TraceState,
    bind_identity,
    bind_request_context,
    capture_context,
    context_scope,
    current_context,
    request_state,
    reset_request_context,
    run_in_context,
    set_request_context,
    set_trace_id,
)


class RequestContextTest(unittest.TestCase):
    """请求级共享状态与任务局部快照的行为测试。"""

    def test_bind_and_reset_restores_previous_state(self) -> None:
        """bind_request_context 后 reset 应恢复绑定前的空状态。"""
        token = bind_request_context("req-1")
        self.assertEqual(current_context().request_id, "req-1")
        reset_request_context(token)
        self.assertEqual(current_context().request_id, "")

    def test_trace_state_isolation_between_requests(self) -> None:
        """两个请求的 TraceState 互不影响。"""
        # 先绑定干净基线，隔离其他测试可能遗留的上下文状态。
        baseline = bind_request_context("req-baseline")
        try:
            token_a = bind_request_context("req-a")
            set_trace_id("trace-a")
            token_b = bind_request_context("req-b")
            set_trace_id("trace-b")
            try:
                self.assertEqual(current_context().request_id, "req-b")
                self.assertEqual(current_context().trace_id, "trace-b")
            finally:
                reset_request_context(token_b)
                reset_request_context(token_a)
            self.assertEqual(current_context().request_id, "req-baseline")
            self.assertEqual(current_context().trace_id, "")
        finally:
            reset_request_context(baseline)

    def test_set_request_context_legacy_compat(self) -> None:
        """旧调用 set_request_context 仍能写入 request_id/session_id。"""
        token = bind_request_context("req-x")
        try:
            set_request_context(session_id="sess-1", run_id="run-1")
            context = current_context()
            self.assertEqual(context.session_id, "sess-1")
            self.assertEqual(context.run_id, "run-1")
            self.assertEqual(context.request_id, "req-x")
        finally:
            reset_request_context(token)

    def test_context_scope_restores_parent_snapshot(self) -> None:
        """context_scope 退出后应恢复父级快照。"""
        token = bind_request_context("req-y")
        try:
            set_request_context(session_id="parent")
            with context_scope(session_id="child", route="agent_loop"):
                context = current_context()
                self.assertEqual(context.session_id, "child")
                self.assertEqual(context.route, "agent_loop")
            self.assertEqual(current_context().session_id, "parent")
            self.assertEqual(current_context().route, "")
        finally:
            reset_request_context(token)

    def test_run_in_context_keeps_state_in_thread(self) -> None:
        """capture_context + run_in_context 跨线程保留 request/trace 关联。"""
        token = bind_request_context("req-thread")
        set_trace_id("trace-thread")
        try:
            captured = capture_context()
            result: dict[str, str] = {}

            def read() -> None:
                context = current_context()
                result["request_id"] = context.request_id
                result["trace_id"] = context.trace_id

            thread = threading.Thread(target=lambda: run_in_context(captured, read))
            thread.start()
            thread.join(timeout=5)
            self.assertEqual(result.get("request_id"), "req-thread")
            self.assertEqual(result.get("trace_id"), "trace-thread")
        finally:
            reset_request_context(token)

    def test_bind_identity_writes_user_and_org(self) -> None:
        """bind_identity 写入 user_id/org_id。"""
        token = bind_request_context("req-identity")
        try:
            bind_identity("user-1", "org-1")
            context = current_context()
            self.assertEqual(context.user_id, "user-1")
            self.assertEqual(context.org_id, "org-1")
        finally:
            reset_request_context(token)

    def test_trace_state_dataclass_defaults(self) -> None:
        """TraceState 默认值应稳定。"""
        state = TraceState()
        self.assertEqual(state.org_id, "default")
        self.assertEqual(state.request_id, "")


if __name__ == "__main__":
    unittest.main()
