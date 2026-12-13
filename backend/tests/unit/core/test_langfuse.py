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
    _obs_context,
    _summarize_params,
    _summarize_results,
    _summarize_value,
    _truncate_text,
    a_route_is_active,
    a_route_scope,
    build_langchain_callback,
    child_trace_scope,
    root_trace_scope,
    traced_tool,
)


class _Obs:
    """记录 update 调用的 observation 替身；带 trace_id/id 供上下文挂载断言。"""

    def __init__(self, trace_id="trace-1", span_id="span-1"):
        self.trace_id = trace_id
        self.id = span_id
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def end(self):
        pass


class _CM:
    """start_as_current_observation 返回的上下文管理器替身。"""

    _counter = 0

    def __init__(self, owner, kwargs):
        self.owner = owner
        self.kwargs = kwargs

    def __enter__(self):
        _CM._counter += 1
        obs = _Obs(trace_id="trace-1", span_id=f"span-{_CM._counter}")
        self.owner.started.append(self.kwargs)
        self.owner.obs.append(obs)
        return obs

    def __exit__(self, *exc):
        return False


class _FakeClient:
    """记录已创建 observation 参数的最小客户端替身。"""

    def __init__(self):
        self.started = []
        self.obs = []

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

    def test_output_contains_result_preview(self):
        """traced_tool 的 output 应包含命中总数与检索结果正文预览。"""
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            result = _impl(
                object(),
                MilvusSearchParams(question="q", top_k=10),
                object(),
            )
        self.assertEqual(result, {"cases": [{"id": "c1"}]})
        output = client.obs[-1].updates[-1]["output"]
        self.assertEqual(output["hits"], 1)
        self.assertIn("cases", output)
        self.assertEqual(len(output["cases"]), 1)
        self.assertIn("c1", output["cases"][0])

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


class TruncateTextTest(unittest.TestCase):
    """_truncate_text 应按阈值截断并保留省略标记。"""

    def test_short_text_unchanged(self):
        self.assertEqual(_truncate_text("abc", max_chars=10), "abc")

    def test_long_text_truncated(self):
        out = _truncate_text("x" * 100, max_chars=10)
        self.assertEqual(len(out), 10 + len("…[截断，共100字符]"))
        self.assertIn("截断", out)

    def test_none_passthrough(self):
        self.assertIsNone(_truncate_text(None))


class _SummarizeResultsTest(unittest.TestCase):
    """_summarize_results 应返回命中数 + 前 N 条截断正文。"""

    def test_summarizes_cases(self):
        result = {"cases": [{"case_id": "c1", "title": "暴雨过程"}, {"case_id": "c2", "title": "高温过程"}]}
        summary = _summarize_results(result, "cases", max_items=1, max_chars=100)
        self.assertEqual(summary["hits"], 2)
        self.assertEqual(len(summary["cases"]), 1)
        self.assertIn("暴雨过程", summary["cases"][0])

    def test_empty_list(self):
        summary = _summarize_results({"chunks": []}, "chunks")
        self.assertEqual(summary["hits"], 0)
        self.assertEqual(summary["chunks"], [])


class ObservationContextTest(unittest.TestCase):
    """显式 trace_context 挂载：子 observation 必须挂到父，退出后上下文恢复。"""

    def test_root_does_not_pass_trace_context(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with root_trace_scope(name="root", input={"q": 1}):
                pass
        kwargs = client.started[0]
        self.assertEqual(kwargs["name"], "root")
        self.assertNotIn("trace_context", kwargs)

    def test_child_attaches_to_root_via_trace_context(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with root_trace_scope(name="root") as root:
                with child_trace_scope(name="child", as_type="agent") as child:
                    pass
        # root 先创建，child 后创建：child 必须显式携带 root 的 trace_id/span_id。
        self.assertEqual(client.started[0]["name"], "root")
        child_kwargs = client.started[1]
        self.assertEqual(child_kwargs["name"], "child")
        self.assertEqual(child_kwargs["trace_context"], {
            "trace_id": root.trace_id,
            "parent_span_id": root.id,
        })

    def test_three_level_nesting_parent_chain(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with root_trace_scope(name="root") as root:
                with child_trace_scope(name="agent", as_type="agent") as agent:
                    with child_trace_scope(name="tool", as_type="tool") as tool:
                        with child_trace_scope(
                            name="gen", as_type="generation", model="m",
                        ) as gen:
                            pass
        started = client.started
        self.assertEqual(started[1]["trace_context"], {
            "trace_id": root.trace_id, "parent_span_id": root.id,
        })
        self.assertEqual(started[2]["trace_context"], {
            "trace_id": agent.trace_id, "parent_span_id": agent.id,
        })
        self.assertEqual(started[3]["trace_context"], {
            "trace_id": tool.trace_id, "parent_span_id": tool.id,
        })
        self.assertEqual(started[3]["model"], "m")

    def test_context_restored_after_nested_exit(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with root_trace_scope(name="root") as root:
                with child_trace_scope(name="child") as child:
                    # child 内上下文指向 child
                    self.assertEqual(_obs_context(
                        type("X", (), {"trace_id": "trace-1", "id": "span-2"})()
                    ), {"trace_id": "trace-1", "span_id": "span-2"})
                # child 退出后上下文恢复为 root：兄弟 span 必须挂到 root
                with child_trace_scope(name="sibling"):
                    self.assertEqual(
                        client.started[2]["trace_context"],
                        {"trace_id": root.trace_id, "parent_span_id": root.id},
                    )
            # root 退出后上下文清空：新 child 不再携带 trace_context
            with child_trace_scope(name="orphan") as orphan:
                self.assertNotIn("trace_context", client.started[-1])

    def test_child_without_parent_has_no_trace_context(self):
        client = _FakeClient()
        with patch("app.core.langfuse.get_langfuse", return_value=client):
            with child_trace_scope(name="solo") as solo:
                pass
        self.assertNotIn("trace_context", client.started[0])


if __name__ == "__main__":
    unittest.main()
