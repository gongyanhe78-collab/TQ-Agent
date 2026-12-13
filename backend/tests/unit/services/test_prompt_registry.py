"""Prompt 版本库测试（阶段7，SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine

from app.db.base import Base
from app.db.prompt_repository import PromptRepository
from app.services.prompt_registry import PromptNotFound, PromptRegistry


class PromptRegistryTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的 Prompt 版本库测试基类。"""

    def setUp(self) -> None:
        """重建内存表并准备一个已启用版本。"""
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.repo = PromptRepository(self.engine)
        self.repo.publish(name="supervisor.main", content="你是主Agent {context}", params={"context": "默认"})
        self.registry = PromptRegistry(self.repo, enabled=True, default_version="latest")

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def test_get_enabled_and_render(self) -> None:
        """取启用版本并渲染占位符。"""
        template = self.registry.get_prompt("supervisor.main")
        self.assertEqual(template["version"], 1)
        self.assertTrue(template["enabled"])
        rendered = self.registry.render_prompt("supervisor.main", {"context": "气象问答"})
        self.assertIn("气象问答", rendered)

    def test_publish_switches_enabled(self) -> None:
        """发布新版本后启用版本切换。"""
        self.registry.publish_prompt("supervisor.main", "新版提示词", params={})
        current = self.registry.get_prompt("supervisor.main")
        self.assertEqual(current["version"], 2)
        self.assertEqual(current["content"], "新版提示词")
        old = self.repo.get("supervisor.main", version=1)
        self.assertFalse(old["enabled"])

    def test_rollback(self) -> None:
        """回滚后旧版本重新启用。"""
        self.registry.publish_prompt("supervisor.main", "v2", params={})
        rolled = self.registry.rollback_prompt("supervisor.main", 1)
        self.assertEqual(rolled["version"], 1)
        current = self.registry.get_prompt("supervisor.main")
        self.assertEqual(current["version"], 1)

    def test_ab_variant(self) -> None:
        """ab_split 比例下按 request_id 稳定分桶。"""
        self.repo.set_ab_split("supervisor.main", 1.0)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "B")
        self.repo.set_ab_split("supervisor.main", 0.0)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "A")
        # 无 ab_split 时全量 A
        self.repo.set_ab_split("supervisor.main", None)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "A")

    def test_seed_if_missing(self) -> None:
        """种子写入只补缺失模板，已存在不覆盖。"""
        written = self.repo.seed_if_missing([
            {"name": "supervisor.main", "content": "不覆盖"},
            {"name": "subagent.pg", "content": "PG 子 Agent"},
        ])
        self.assertEqual(written, 1)
        self.assertEqual(self.registry.get_prompt("supervisor.main")["content"], "你是主Agent {context}")

    def test_disabled_returns_none(self) -> None:
        """关闭注册表时 get 返回 None。"""
        disabled = PromptRegistry(self.repo, enabled=False)
        self.assertIsNone(disabled.get_prompt("supervisor.main"))
        with self.assertRaises(PromptNotFound):
            disabled.render_prompt("supervisor.main")


if __name__ == "__main__":
    unittest.main()
