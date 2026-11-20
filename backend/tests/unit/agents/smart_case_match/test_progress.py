"""进度表监听机制单元测试（子 Agent 内部进度 → SSE 桥接的数据源）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.workflow import progress


class TestProgressListeners(unittest.TestCase):
    """progress.set_listener/update/remove_listener 契约。"""

    def setUp(self) -> None:
        """清理进度表与监听，避免跨用例串扰。"""
        progress.remove("test-run-1")
        progress.remove("test-run-2")
        progress.remove_listener("test-run-1")
        progress.remove_listener("test-run-2")

    def test_listener_receives_snapshot_on_update(self) -> None:
        """注册监听后 update 应把完整快照推给回调。"""
        received: list[dict] = []

        def on_progress(snapshot: dict) -> None:
            received.append(snapshot)

        progress.set_listener("test-run-1", on_progress)
        progress.update("test-run-1", "extract_case_references", "正在提炼第 2/3 个相似个例", 75)

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["node"], "extract_case_references")
        self.assertEqual(received[0]["message"], "正在提炼第 2/3 个相似个例")
        self.assertEqual(received[0]["percentage"], 75)
        self.assertIn("updated_at_ms", received[0])

    def test_listener_removed_stops_callback(self) -> None:
        """remove_listener 后 update 不应再调用回调。"""
        received: list[dict] = []

        def on_progress(snapshot: dict) -> None:
            received.append(snapshot)

        progress.set_listener("test-run-1", on_progress)
        progress.update("test-run-1", "normalize_input", "输入已标准化", 8)
        progress.remove_listener("test-run-1")
        progress.update("test-run-1", "structured_recall", "已召回 6 个结构化候选", 22)

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["message"], "输入已标准化")

    def test_listener_exception_does_not_break_update(self) -> None:
        """回调抛异常时 update 不应崩溃（进度推送失败不影响主链路）。"""
        def on_progress(snapshot: dict) -> None:
            raise RuntimeError("sink boom")

        progress.set_listener("test-run-1", on_progress)
        progress.update("test-run-1", "assemble_result", "正在校验并组装最终结果", 98)
        # 异常被吞掉，进度表仍写入快照。
        self.assertEqual(progress.get("test-run-1")["message"], "正在校验并组装最终结果")

    def test_update_clamps_percentage(self) -> None:
        """百分比越界时夹紧到 0-100。"""
        progress.update("test-run-2", "node-x", "越界", 150)
        self.assertEqual(progress.get("test-run-2")["percentage"], 100)
        progress.update("test-run-2", "node-x", "越界", -3)
        self.assertEqual(progress.get("test-run-2")["percentage"], 0)


if __name__ == "__main__":
    unittest.main()
