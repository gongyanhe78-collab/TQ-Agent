"""langfuse 埋点工具单元测试：traced_tool 参数摘要修复与 A 路线去重。"""

from __future__ import annotations

import os
import sys
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.agents.tools.schemas import MilvusSearchParams
from app.core.config import Settings
from app.core.langfuse import (
    _summarize_params,
    _summarize_value,
    a_route_is_active,
    a_route_scope,
    build_langchain_callback,
    traced_tool,
)


class _Obs:
    """记录 update 调用的 observation 替身。"""

    def __init__(self):
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        pass


class _CM:
    """start_as_current_observation 返回的上下文管理器替身。"""

    def __init__(self, owner, kwargs):
        self.owner = owner
        self.kwargs = kwargs

    def __enter__(self):
        self.owner.started.append(self.kwargs)
        return _Obs()

    def __exit__(self, *exc):
        return False


class _FakeClient:
    """记录已创建 observation 参数的最小客户端替身。"""

    def __init__(self):
        self.started = []

    def start_as_current_observation(self, **kwargs):
        return _CM(self, kwargs)


@traced_tool("my_tool", count_key="cases")
def _impl(settings, params, embedding_client):
    """测试用工具实现：位置参数签名，返回固定结果。"""
    return {"cases": [{"id": "c1"}]}


def _no_langfuse_settings() -> Settings:
    """构造未配置 Langfuse 的测试配置。"""
    with patch.dict(os.environ, {}, clear=True):
        return Settings.from_env(dotenv_path=None)


class SummarizeParamsTest(unittest.TestCase):
    """_summarize_params 应把 pydantic 模型转 dict 摘要，基础设施对象保留类型名。"""

    def test_pydantic_model_dumped_and_infra_abbreviated(self):
        params = MilvusSearchParams(
            question="最大风速",
            top_k=10,
            case_ids=["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9"],
        )
        summary = _summarize_params({
            "settings": object(),
            "params": params,
            "embedding_client": object(),
        })
        self.assertEqual(summary["params"]["question"], "最大风速")
        self.assertEqual(summary["params"]["top_k"], 10)
        # 9 个 case_ids 超过 8 个 → 只留长度
        self.assertEqual(summary["params"]["case_ids"], "list[9]")
        # 基础设施对象 → 类型名
        self.assertEqual(summary["settings"], "object")
        self.assertEqual(summary["embedding_client"], "object")


    def test_date_and_datetime_serialized_to_iso(self):
        """date/datetime 参数应序列化为 ISO 文本，避免工具参数显示为 "date"。"""
        self.assertEqual(_summarize_value(date(2025, 7, 1)), "2025-07-01")
        self.assertEqual(
            _summarize_value(datetime(2025, 7, 1, 8, 30)),
            "2025-07-01T08:30:00",
        )
        self.assertEqual(_summarize_value(None), None)


class TracedToolTest(unittest.TestCase):
    """traced_tool 应兼容位置参数调用，并支持 A 路线去重。"""

    def test_captures_positional_args_by_signature(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            result = _impl(
                object(),
                MilvusSearchParams(question="q", top_k=10),
                object(),
            )
        self.assertEqual(result, {"cases": [{"id": "c1"}]})
        started = client.started[-1]
        self.assertEqual(started["name"], "my_tool")
        self.assertEqual(started["as_type"], "tool")
        params = started["input"]["params"]
        self.assertEqual(params["params"]["question"], "q")
        self.assertEqual(params["params"]["top_k"], 10)
        self.assertEqual(params["settings"], "object")
        self.assertEqual(params["embedding_client"], "object")

    def test_skips_manual_observation_when_a_route_active(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with a_route_scope():
                result = _impl(object(), MilvusSearchParams(question="q"), object())
        self.assertEqual(result, {"cases": [{"id": "c1"}]})
        # A 路线激活期间不创建手动 observation，避免与 callback 重复。
        self.assertEqual(client.started, [])


class ARouteScopeTest(unittest.TestCase):
    """a_route_scope 应置位并在退出后复位。"""

    def test_flag_set_and_reset(self):
        self.assertFalse(a_route_is_active())
        with a_route_scope():
            self.assertTrue(a_route_is_active())
        self.assertFalse(a_route_is_active())


class BuildCallbackTest(unittest.TestCase):
    """build_langchain_callback 未启用或关闭 A 路线时应返回 None。"""

    def test_returns_none_when_langfuse_disabled(self):
        settings = _no_langfuse_settings()
        with patch("app.core.langfuse.get_langfuse", return_value=None):
            self.assertIsNone(build_langchain_callback(settings))

    def test_returns_none_when_a_route_disabled(self):
        with patch.dict(os.environ, {"LANGFUSE_A_ROUTE_ENABLED": "false"}, clear=True):
            settings = Settings.from_env(dotenv_path=None)
        with patch("app.core.langfuse.get_langfuse", return_value=_FakeClient()):
            self.assertIsNone(build_langchain_callback(settings))


if __name__ == "__main__":
    unittest.main()
