"""动态配置仓储测试（阶段8，SQLite 内存库）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine

from app.db.base import Base
from app.db.config_repository import ConfigRepository


class ConfigRepositoryTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的动态配置仓储测试基类。"""

    def setUp(self) -> None:
        """重建内存表并准备仓储。"""
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.repo = ConfigRepository(self.engine)

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def test_upsert_and_get(self) -> None:
        """新增后可按 key 读取完整规则。"""
        rule = {
            "default_value": "qwen3.7-flash",
            "variants": [{"value": "qwen3.8-flash", "weight": 0.1}],
            "enabled": True,
        }
        row = self.repo.upsert("dashscope_chat_model", rule, updated_by="admin")
        self.assertEqual(row["key"], "dashscope_chat_model")
        self.assertEqual(row["version"], 1)
        loaded = self.repo.get("dashscope_chat_model")
        self.assertEqual(loaded["rule"]["default_value"], "qwen3.7-flash")
        self.assertEqual(loaded["version"], 1)

    def test_upsert_increments_version(self) -> None:
        """更新同 key 时 version 自增，便于按版本追踪变更。"""
        self.repo.upsert("dashscope_chat_model", {"default_value": "a", "variants": []})
        row = self.repo.upsert("dashscope_chat_model", {"default_value": "b", "variants": []})
        self.assertEqual(row["version"], 2)

    def test_delete(self) -> None:
        """删除后 get 返回 None，再次删除返回 False。"""
        self.repo.upsert("dashscope_chat_model", {"default_value": "a", "variants": []})
        self.assertTrue(self.repo.delete("dashscope_chat_model"))
        self.assertIsNone(self.repo.get("dashscope_chat_model"))
        self.assertFalse(self.repo.delete("dashscope_chat_model"))

    def test_list_all_sorted(self) -> None:
        """list_all 按 key 升序返回全部配置。"""
        self.repo.upsert("b", {"default_value": 1, "variants": []})
        self.repo.upsert("a", {"default_value": 1, "variants": []})
        keys = [row["key"] for row in self.repo.list_all()]
        self.assertEqual(keys, ["a", "b"])


if __name__ == "__main__":
    unittest.main()