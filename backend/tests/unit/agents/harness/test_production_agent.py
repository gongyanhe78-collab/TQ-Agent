"""Deep Agents 生产 harness 单元测试：子 Agent 工具隔离、图编译与委派链路（S6）。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.tools import tool

from app.agents.harness import build_production_agent, build_subagent_specs
from app.agents.harness.stream_model_middleware import (
    StreamModelMiddleware,
    stream_emit,
)
from app.agents.harness.cancellation import CancellationMiddleware
from app.agents.harness.repeat_guard import RepeatCallGuardMiddleware
from app.agents.harness.delegation_tail_guard import DelegationTailGuardMiddleware
from app.core.config import Settings


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


class _FakeClient:
    """OpenAI 兼容假客户端：按调用顺序返回预置响应，验证 Deep Agent 委派链路。"""

    def __init__(self, queue: list) -> None:
        self.queue = list(queue)

    def chat(self, messages=None, tools=None, temperature: float = 0.1, model: str | None = None, **kwargs):
        """按队列返回下一个预置响应；队列耗尽时返回空回答。"""
        if not self.queue:
            return {"content": "完成。", "tool_calls": []}
        item = self.queue.pop(0)
        if callable(item):
            return item(messages or [])
        return item

    def stream_chat(self, messages, tools=None, temperature: float = 0.1, model=None, **kwargs):
        """把 chat() 预置响应转换为流式块，供主 Agent 流式中间件测试使用。"""
        response = self.chat(
            messages=messages,
            tools=tools,
            temperature=temperature,
            model=model,
        )
        content = str(response.get("content") or "")
        if content:
            yield {
                "content": content,
                "tool_calls": None,
                "usage": None,
                "finish_reason": None,
            }
        for index, item in enumerate(response.get("tool_calls") or []):
            yield {
                "content": "",
                "tool_calls": [{**item, "index": index}],
                "usage": None,
                "finish_reason": "tool_calls",
            }


def _tool_call(name: str, args: dict, call_id: str) -> dict:
    """构造 OpenAI 格式 tool_call。"""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


# 记录假工具真实被调用情况，验证隔离子 Agent 确实执行了委派工具。
fake_tool_calls: list[str] = []


@tool("pg_find_cases")
def _fake_pg_find_cases(
    disasters: list[str] | None = None,
    regions: list[str] | None = None,
    year: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    metrics: list[str] | None = None,
    limit: int = 30,
) -> dict:
    """假 pg_find_cases：返回固定个例，避免单测依赖真实数据库。"""
    fake_tool_calls.append("pg_find_cases")
    return {
        "cases": [{
            "case_id": "c1",
            "case_code": "2025-07-01",
            "title": "7 月 2-3日分散性暴雨天气过程",
            "start_date": "2025-07-02",
            "end_date": "2025-07-03",
            "disasters": ["暴雨"],
            "regions": ["山西"],
            "metrics": [],
        }]
    }


@tool("pg_count_cases")
def _fake_pg_count_cases(
    disasters: list[str] | None = None,
    regions: list[str] | None = None,
    year: int | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    metrics: list[str] | None = None,
    group_by: list[str] | None = None,
    limit: int = 100,
) -> dict:
    """假 pg_count_cases：返回固定计数。"""
    return {
        "total": 6,
        "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
        "case_ids": ["c1", "c2", "c3", "c4", "c5", "c6"],
    }


@tool("milvus_search_chunks")
def _fake_milvus_search_chunks(
    question: str,
    case_ids: list[str] | None = None,
    top_k: int = 10,
) -> dict:
    """假 milvus_search_chunks：返回固定文本块。"""
    return {
        "chunks": [{
            "chunk_id": "chunk1",
            "case_id": "c1",
            "case_code": "2025-07-01",
            "chunk_type": "summary",
            "title": "7 月 2-3日分散性暴雨天气过程 -> 实况描述",
            "text": "最大风速 34.5m/s，达到 12 级。",
            "score": 0.9,
            "seq": 0,
        }]
    }


@tool("object_lookup_images")
def _fake_object_lookup_images(
    case_ids: list[str],
    disasters: list[str] | None = None,
    max_images: int = 8,
) -> dict:
    """假 object_lookup_images：返回空图件清单。"""
    return {"images": []}


@tool("smart_case_match_search")
def _fake_smart_case_match_search(
    process_name: str = "",
    start_date: str = "",
    end_date: str = "",
    date: str = "",
    disaster_types: list[str] | None = None,
    affected_areas: list[str] | None = None,
    observation_description: str = "",
    circulation_description: str = "",
    intensity_description: str = "",
    metric_descriptions: dict | None = None,
    raw_query: str = "",
    progress_id: str = "",
    diversity_mode: str = "moderate",
    include_images: bool = True,
    previous_results: dict | None = None,
    follow_up: str = "",
) -> dict:
    """假 smart_case_match_search：返回固定相似个例匹配结果，避免单测依赖真实数据库。"""
    return {
        "matched_cases": [],
        "report": "（假数据）相似个例匹配研判报告",
        "forecast_summary": {},
        "forecast_tips": [],
        "warnings": [],
    }


def _fake_tools() -> list:
    """构造全部五个白名单工具的假实现（不访问外部存储）。"""
    return [
        _fake_pg_find_cases,
        _fake_pg_count_cases,
        _fake_milvus_search_chunks,
        _fake_object_lookup_images,
        _fake_smart_case_match_search,
    ]


class TestSubagentSpecs(unittest.TestCase):
    """子 Agent 规格：隔离模式与工具白名单。"""

    def test_three_isolated_subagents_with_tool_whitelist(self) -> None:
        """应存在 pg/milvus/smart_case_match/object 四个隔离子 Agent，工具严格隔离。"""
        specs = build_subagent_specs(_settings(), _fake_tools())

        by_name = {spec["name"]: spec for spec in specs}
        self.assertEqual(
            {spec["name"] for spec in specs},
            {"pg_agent", "milvus_agent", "smart_case_match_agent", "object_agent"},
        )
        pg_tools = [t.name for t in by_name["pg_agent"]["tools"]]
        self.assertEqual(pg_tools, ["pg_find_cases", "pg_count_cases"])
        self.assertEqual(
            [t.name for t in by_name["milvus_agent"]["tools"]],
            ["milvus_search_chunks"],
        )
        self.assertEqual(
            [t.name for t in by_name["smart_case_match_agent"]["tools"]],
            ["smart_case_match_search"],
        )
        self.assertEqual(
            [t.name for t in by_name["object_agent"]["tools"]],
            ["object_lookup_images"],
        )
        for spec in specs:
            self.assertEqual(spec["mode"], "isolated")
            self.assertFalse(
                any(isinstance(mw, StreamModelMiddleware) for mw in spec["middleware"])
            )


class TestProductionAgent(unittest.TestCase):
    """生产 agent：可编译且具备 plan + 委派能力。"""

    def test_compiles_with_plan_and_subagents(self) -> None:
        """编译后的图应包含模型/工具节点，且带 write_todos 与 task 委派能力。"""
        agent = build_production_agent(_settings(), _FakeClient([]), _fake_tools())
        self.assertIsNotNone(agent)
        nodes = set(agent.get_graph().nodes)
        self.assertIn("model", nodes)
        self.assertIn("tools", nodes)

    def test_s6_delegation_round_with_fake_client(self) -> None:
        """S6：一轮真实委派（write_todos 计划 → task 委派 pg_agent → 最终回答）。"""
        queue = [
            {"content": "", "tool_calls": [_tool_call("write_todos", {"todos": [
                {"content": "统计 7 月灾害次数", "status": "in_progress"},
            ]}, "t1")]},
            {"content": "", "tool_calls": [_tool_call("task", {
                "subagent_type": "pg_agent",
                "description": "统计 2025 年 7 月山西灾害次数并按灾种分组",
            }, "t2")]},
            {"content": "", "tool_calls": [_tool_call("pg_find_cases", {
                "year": 2025, "regions": ["山西"], "start_date": "2025-07-01",
                "end_date": "2025-07-31", "limit": 10,
            }, "t3")]},
            {"content": "已检索到 6 个 7 月个例。"},
            {"content": "2025 年 7 月山西共发生 6 次灾害，其中暴雨 3 次。"},
        ]
        agent = build_production_agent(_settings(), _FakeClient(queue), _fake_tools())
        out = agent.invoke({
            "messages": [{"role": "user",
                          "content": "2025年7月山西发生了多少次灾害，其中暴雨几次"}]
        })
        tool_names = []
        task_reports = []
        for message in out["messages"]:
            for tool_call in (getattr(message, "tool_calls", None) or []):
                tool_names.append(tool_call.get("name"))
            content = getattr(message, "content", "")
            if isinstance(content, str) and "已检索到 6 个 7 月个例" in content:
                task_reports.append(content)
        self.assertIn("write_todos", tool_names)
        self.assertIn("task", tool_names)
        # 隔离子 Agent 确实执行了 pg_find_cases（内部调用被记录）。
        self.assertEqual(fake_tool_calls, ["pg_find_cases"])
        # 委派报告回传给主 Agent。
        self.assertEqual(len(task_reports), 1)
        # 最终回答包含确定性计数结果。
        final_content = "".join(
            str(m.content) for m in out["messages"]
            if isinstance(getattr(m, "content", ""), str)
        )
        self.assertIn("共发生 6 次", final_content)

    def test_main_agent_final_answer_enters_stream_emit(self) -> None:
        """编译图真实 invoke 时，主 Agent 最终正文应经中间件进入 emit。"""
        client = _FakeClient([
            {"content": "这是主 Agent 的最终流式回答。", "tool_calls": []},
        ])
        agent = build_production_agent(_settings(), client, _fake_tools())
        received: list[str] = []

        with stream_emit(received.append):
            out = agent.invoke({
                "messages": [{"role": "user", "content": "请给出最终分析"}],
            })

        self.assertEqual("".join(received), "这是主 Agent 的最终流式回答。")
        self.assertEqual(out["messages"][-1].content, "这是主 Agent 的最终流式回答。")


class TestSharedClientWiring(unittest.TestCase):
    """build_production_agent 应复用进程级共享客户端，避免 deep 图内重复建连。"""

    def test_forwards_shared_clients_to_runtime_tools(self) -> None:
        """未显式传入 tools 时，应把 retriever/embedding/reranker 转发给 build_runtime_tools。"""
        settings = _settings()
        fake_client = _FakeClient([])
        retriever = object()
        embedding = object()
        rerank = object()

        with patch(
            "app.agents.harness.deep_agents_runtime.build_runtime_tools",
            return_value=_fake_tools(),
        ) as mock_build:
            build_production_agent(
                settings,
                fake_client,
                retriever=retriever,
                embedding_client=embedding,
                reranker=rerank,
            )

        kwargs = mock_build.call_args.kwargs
        self.assertIs(kwargs.get("retriever"), retriever)
        self.assertIs(kwargs.get("embedding_client"), embedding)
        self.assertIs(kwargs.get("reranker"), rerank)


class TestChineseTodoPrompt(unittest.TestCase):
    """方案 A：主 Agent 输出中文硬约束 + 自定义中文 write_todos 提示。"""

    def test_production_prompt_forbids_process_narration(self) -> None:
        """第 6 条应强制中文结论，禁止英文叙述与计划回显。"""
        from app.agents.harness.deep_agents_runtime import _PRODUCTION_SYSTEM_PROMPT
        self.assertIn("必须用中文直接给出用户要的结论", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("禁止在最终回答中输出思考过程、英文叙述", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("JSON 回显", _PRODUCTION_SYSTEM_PROMPT)
        # 去编号输出：主 Agent 最终回答不得出现 P/C/R/I 编号。
        self.assertIn("禁止在最终回答中出现任何引用编号", _PRODUCTION_SYSTEM_PROMPT)

    def test_custom_todo_prompt_is_chinese(self) -> None:
        """中文 write_todos 提示应替换 langchain 英文默认提示。"""
        from app.agents.harness.deep_agents_runtime import (
            _WRITE_TODOS_SYSTEM_PROMPT,
            _WRITE_TODOS_TOOL_DESCRIPTION,
        )
        self.assertIn("write_todos 工具", _WRITE_TODOS_SYSTEM_PROMPT)
        self.assertIn("最终答案必须用中文", _WRITE_TODOS_SYSTEM_PROMPT)
        self.assertIn("禁止并行多次调用", _WRITE_TODOS_SYSTEM_PROMPT)
        self.assertIn("收尾要求", _WRITE_TODOS_TOOL_DESCRIPTION)
        # P0-3：write_todos 契约提示明确 todos 必填，避免模型漏传字段被拒。
        self.assertIn("todos 参数", _WRITE_TODOS_SYSTEM_PROMPT)
        self.assertIn("必须传入 todos", _WRITE_TODOS_TOOL_DESCRIPTION)
        self.assertIn("最终答案用中文", _WRITE_TODOS_TOOL_DESCRIPTION)

    def test_build_production_agent_uses_custom_todo_middleware(self) -> None:
        """生产图应同时挂自定义 TodoListMiddleware 与主 Agent 流式中间件。"""
        from app.agents.harness.deep_agents_runtime import (
            _WRITE_TODOS_SYSTEM_PROMPT,
            _WRITE_TODOS_TOOL_DESCRIPTION,
        )
        with patch("deepagents.create_deep_agent") as mock_create:
            build_production_agent(_settings(), _FakeClient([]), _fake_tools())
        middleware = mock_create.call_args.kwargs["middleware"]
        self.assertEqual(len(middleware), 5)
        self.assertTrue(
            any(isinstance(item, RepeatCallGuardMiddleware) for item in middleware)
        )
        self.assertTrue(
            any(isinstance(item, DelegationTailGuardMiddleware) for item in middleware)
        )

        mw = next(item for item in middleware if hasattr(item, "system_prompt"))
        self.assertEqual(mw.system_prompt, _WRITE_TODOS_SYSTEM_PROMPT)
        self.assertEqual(mw.tool_description, _WRITE_TODOS_TOOL_DESCRIPTION)
        self.assertTrue(
            any(isinstance(item, StreamModelMiddleware) for item in middleware)
        )
        self.assertTrue(
            any(isinstance(item, CancellationMiddleware) for item in middleware)
        )

    def test_production_prompt_has_cross_turn_rule(self) -> None:
        """方案4：_PRODUCTION_SYSTEM_PROMPT 应包含跨轮指代白名单规则。"""
        from app.agents.harness.deep_agents_runtime import _PRODUCTION_SYSTEM_PROMPT
        self.assertIn("跨轮指代", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("强制白名单", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("禁止按日期窗/灾种重新全库检索", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("委派 milvus_agent / object_agent 时，case_ids 必须等于该白名单", _PRODUCTION_SYSTEM_PROMPT)


    def test_production_prompt_has_delegation_and_case_id_rules(self) -> None:
        """P0-3：主 Agent 提示词应明确委派目标白名单与 case_id 原样复制规则。"""
        from app.agents.harness.deep_agents_runtime import _PRODUCTION_SYSTEM_PROMPT
        self.assertIn("委派目标只能是子 Agent", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("禁止把工具名当作委派目标", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("case_id 必须从任务文本", _PRODUCTION_SYSTEM_PROMPT)
        self.assertIn("禁止用完全相同参数重复调用", _PRODUCTION_SYSTEM_PROMPT)

    def test_build_production_agent_system_prompt_override(self) -> None:
        """显式 system_prompt（A/B B 版）时跳过 prompt_resolver 解析并传入图。"""
        class _CountingResolver:
            """记录 get_prompt 调用次数。"""

            def __init__(self):
                """初始化计数器。"""
                self.calls = 0

            def get_prompt(self, name):
                """计数并返回假模板。"""
                self.calls += 1
                return {"content": "A 版提示词"}

        resolver = _CountingResolver()
        with patch("deepagents.create_deep_agent") as mock_create:
            build_production_agent(
                _settings(),
                _FakeClient([]),
                _fake_tools(),
                prompt_resolver=resolver,
                system_prompt="B 版提示词",
            )
        self.assertEqual(resolver.calls, 0)
        self.assertEqual(mock_create.call_args.kwargs["system_prompt"], "B 版提示词")


if __name__ == "__main__":
    unittest.main()
