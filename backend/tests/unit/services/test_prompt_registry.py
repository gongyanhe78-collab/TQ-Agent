"""Prompt 版本库测试（阶段7，SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, delete
from sqlalchemy.orm import Session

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
        self.repo.set_ab_split("supervisor.main", 1.0, b_version=1)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "B")
        self.repo.set_ab_split("supervisor.main", 0.0)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "A")
        # 无 ab_split 时全量 A
        self.repo.set_ab_split("supervisor.main", None)
        self.assertEqual(self.registry.resolve_ab_variant("req-1", "supervisor.main"), "A")

    def test_ab_b_version_validation(self) -> None:
        """启用 A/B 必须指定存在的 b_version；0 比例/清除无需 b_version。"""
        with self.assertRaises(ValueError):
            self.repo.set_ab_split("supervisor.main", 0.5)
        with self.assertRaises(ValueError):
            self.repo.set_ab_split("supervisor.main", 0.5, b_version=99)
        # 0 比例与 None 均视为关闭 A/B，不要求 b_version。
        row = self.repo.set_ab_split("supervisor.main", 0.0)
        self.assertEqual(row["ab_split"], 0.0)
        self.assertIsNone(row["ab_b_version"])

    def test_get_prompt_ab_full_b(self) -> None:
        """ab_split=1 且指定 B 版时全部请求走 B 版内容。"""
        self.registry.publish_prompt("supervisor.main", "B 版提示词", params={})
        self.repo.set_ab_split("supervisor.main", 1.0, b_version=2)
        template = self.registry.get_prompt_ab("supervisor.main", "req-any")
        self.assertEqual(template["version"], 2)
        self.assertEqual(template["content"], "B 版提示词")
        self.assertEqual(template["ab_bucket"], "B")

    def test_get_prompt_ab_split_distribution(self) -> None:
        """ab_split=0.5 时不同 request_id 分到 A/B 两桶，同一 request_id 恒定同桶。"""
        self.registry.publish_prompt("supervisor.main", "B 版提示词", params={})
        self.repo.set_ab_split("supervisor.main", 0.5, b_version=2)
        buckets = set()
        for i in range(60):
            template = self.registry.get_prompt_ab("supervisor.main", f"req-{i}")
            buckets.add(template["ab_bucket"])
        self.assertIn("A", buckets)
        self.assertIn("B", buckets)
        # 同一 request_id 恒同桶。
        self.assertEqual(
            self.registry.get_prompt_ab("supervisor.main", "req-fixed")["ab_bucket"],
            self.registry.get_prompt_ab("supervisor.main", "req-fixed")["ab_bucket"],
        )

    def test_get_prompt_ab_no_config_returns_enabled(self) -> None:
        """未启用 A/B 时返回当前启用版本（等价 get_prompt）。"""
        template = self.registry.get_prompt_ab("supervisor.main", "req-1")
        self.assertEqual(template["version"], 1)
        self.assertNotIn("ab_bucket", template)

    def test_get_prompt_ab_b_missing_fallback_to_a(self) -> None:
        """B 版缺失（版本被删）时回退 A 版，保证可用。"""
        self.registry.publish_prompt("supervisor.main", "B 版提示词", params={})
        # 回滚到 v1（启用版本为 v1），A/B 指定 B 版为 v2（非启用版本）。
        self.registry.rollback_prompt("supervisor.main", 1)
        self.repo.set_ab_split("supervisor.main", 1.0, b_version=2)
        # 模拟 B 版被删：直接删除 v2 行（SQLite 内存库）。
        from app.db.models import PromptTemplate
        with Session(self.engine) as session:
            session.execute(delete(PromptTemplate).where(PromptTemplate.version == 2))
            session.commit()
        template = self.registry.get_prompt_ab("supervisor.main", "req-1")
        self.assertEqual(template["version"], 1)
        self.assertEqual(template["ab_bucket"], "A")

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
