# -*- coding: utf-8 -*-
"""Milvus 记忆向量适配器单元测试：created_at 类型归一化与行投影。"""

import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.core.config import Settings
from app.services.vector.milvus_memory_store import (
    MilvusMemoryStore,
    _to_epoch_seconds,
)


def _make_store() -> MilvusMemoryStore:
    """构造一个不触发网络连接的 MilvusMemoryStore 实例。"""
    env = {
        "MILVUS_ENDPOINT": "milvus:19530",
        "MILVUS_DENSE_DIM": "1024",
        "MILVUS_DENSE_TOP_K": "5",
        "MILVUS_SPARSE_TOP_K": "5",
        "MILVUS_RRF_K": "60",
    }
    with patch.dict(os.environ, env, clear=True):
        settings = Settings.from_env(dotenv_path=None)
    return MilvusMemoryStore(settings)


class TestToEpochSeconds(unittest.TestCase):
    """created_at 归一化应兼容 ISO 字符串与 epoch 数值。"""

    def test_iso_with_timezone_parsed(self):
        """带时区偏移的 ISO 字符串应转换为正确的 epoch 秒。"""
        value = "2026-12-16T00:22:34.249945+08:00"
        expected = int(
            datetime(2026, 12, 15, 16, 22, 34, tzinfo=timezone.utc).timestamp()
        )
        self.assertEqual(_to_epoch_seconds(value), expected)

    def test_epoch_int_passthrough(self):
        """整数 epoch 秒应原样返回。"""
        self.assertEqual(_to_epoch_seconds(1690000000), 1690000000)

    def test_epoch_float_truncated(self):
        """浮点 epoch 秒应向下取整为整数。"""
        self.assertEqual(_to_epoch_seconds(1690000000.9), 1690000000)

    def test_epoch_string_digits(self):
        """纯数字字符串应视为 epoch 秒。"""
        self.assertEqual(_to_epoch_seconds("1690000000"), 1690000000)

    def test_none_and_empty_return_zero(self):
        """空值应返回 0，避免写入失败。"""
        self.assertEqual(_to_epoch_seconds(None), 0)
        self.assertEqual(_to_epoch_seconds(""), 0)

    def test_garbage_returns_zero(self):
        """无法解析的字符串应返回 0，不抛异常。"""
        self.assertEqual(_to_epoch_seconds("not-a-date"), 0)


class TestMemoryRow(unittest.TestCase):
    """记忆行投影应把 ISO created_at 转换为 Milvus INT64 字段。"""

    def test_iso_created_at_projected_as_epoch(self):
        """repository 返回的 ISO 时间应被投影为 epoch 秒。"""
        store = _make_store()
        row = store._memory_row(
            {
                "memory_id": "memory-abc123",
                "user_id": "user-1",
                "session_id": "session-1",
                "memory_type": "preference",
                "sensitivity": "normal",
                "status": "active",
                "summary": "回复格式：指标数据用表格展示",
                "dense_vector": [0.1, 0.2],
                "source_message_id": 2259,
                "version": 1,
                "created_at": "2026-12-16T00:22:34.249945+08:00",
            }
        )
        self.assertEqual(row["created_at"], 1797351754)
        self.assertEqual(row["memory_id"], "memory-abc123")
        self.assertEqual(row["version"], 1)

    def test_missing_created_at_defaults_zero(self):
        """缺少 created_at 时投影为 0，不影响写入。"""
        store = _make_store()
        row = store._memory_row(
            {
                "memory_id": "memory-xyz",
                "user_id": "user-2",
                "summary": "关注灾种：暴雨",
                "dense_vector": [0.3],
                "source_message_id": 10,
            }
        )
        self.assertEqual(row["created_at"], 0)

    def test_missing_user_or_vector_returns_none(self):
        """缺 user_id 或向量时整行跳过，返回 None。"""
        store = _make_store()
        self.assertIsNone(store._memory_row({"memory_id": "m"}))
        self.assertIsNone(
            store._memory_row({"memory_id": "m", "user_id": "u", "dense_vector": []})
        )


if __name__ == "__main__":
    unittest.main()
