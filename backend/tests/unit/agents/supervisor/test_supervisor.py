"""Supervisor 主 Agent 集成单元测试：快速路径、串行升级与降级。"""

from __future__ import annotations

import json
import unittest
from datetime import date
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, ToolMessage

from app.agents.supervisor import AgentBudget, SupervisorAgent
from app.agents.protocol import ResultMessage, SubAgentStatus
from app.core.config import Settings
from app.services.query.models import CaseEvidence, MetricEvidence, QueryFilters, RetrievalResult


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _metric(location: str = "") -> MetricEvidence:
    """构造最高气温指标。"""
    return MetricEvidence(
        code="temp_max", name="最高气温", unit="℃",
        value=42.2, location=location, occurred_on=date(2025, 7, 31),
    )


def _case(location: str = "") -> CaseEvidence:
    """构造高温个例。"""
    return CaseEvidence(
        case_id="c-2025-07-06",
        case_code="2025-07-06",
        title="7月28-31日高温天气过程",
        start_date=date(2025, 7, 28),
        end_date=date(2025, 7, 31),
        disasters=("高温",),
        regions=("山西",),
        metrics=(_metric(location),),
    )


def _fake_result(cases, chunks=None) -> RetrievalResult:
    """构造检索结果。

    注意：filters 使用 QueryFilters().to_dict() 的真实形态（恒为非空 dict），
    避免空 dict（falsy）掩盖 dispatch_pg 对 filters 类型的误用。
    """
    return RetrievalResult(
        question="q",
        route="structured_cases",
        filters=QueryFilters().to_dict(),
        cases=cases,
        chunks=chunks or [],
        warnings=[],
    )


class _FakeQa:
    """模拟 QuestionAnswerAgent：记录 synthesize 输入。"""

    def __init__(self) -> None:
        self.last_result = None

    def synthesize(self, result: RetrievalResult) -> dict:
        self.last_result = result
        return {
            "question": result.question,
            "answer": "合成答案",
            "route": result.route,
            "llm_used": True,
            "llm_status": "ok",
            "filters": result.filters,
            "reference_cases": [],
            "cases": [c.to_dict() for c in result.cases],
            "chunks": [c.to_dict() for c in result.chunks],
            "images": [],
            "citations": [],
            "warnings": list(result.warnings),
            "counts": result.counts.to_dict() if result.counts else None,
            "matched_cases": list(result.matched_cases),
            "forecast_summary": dict(result.forecast_summary),
            "forecast_tips": list(result.forecast_tips),
        }

    def synthesize_with_answer(self, result: RetrievalResult, answer: str) -> dict:
        self.last_result = result
        return self.synthesize(result) | {"answer": answer, "llm_used": True}

    def answer(self, question, filters=None, top_k=10) -> dict:
        return self.synthesize(_fake_result([_case("介休樊王")]))


class TestSupervisorAgent(unittest.TestCase):
    """Supervisor 调度行为。"""

    def _build(self, retrieval_result, pg_result=None, milvus_result=None):
        """构造 Supervisor 及 mock 依赖。"""
        settings = _settings()
        retrieval = MagicMock()
        retrieval.retrieve.return_value = retrieval_result
        qa = _FakeQa()
        pg_agent = MagicMock()
        if pg_result is not None:
            pg_agent.run.return_value = pg_result
        milvus_agent = MagicMock()
        if milvus_result is not None:
            milvus_agent.run.return_value = milvus_result
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        supervisor = SupervisorAgent(
            settings, retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
        )
        return supervisor, qa

    def test_fast_path_sufficient_no_agent_loop(self) -> None:
        """指标问句证据充分时直接合成，不进入 agent 循环（普通检索问答仍走 fast_path）。

        说明：C1 统一短路判据为 _needs_deep_agent 后，地点问句（location_question）
        不再 fast_path 短路，这里改用非地点、非深度触发词的指标问句验证 fast_path 本身。
        """
        supervisor, _qa = self._build(_fake_result([_case("介休樊王")]))
        response = supervisor.answer("2025年7月28日山西最高气温是多少")
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(response["agent_runs"], [])
        value = response["cases"][0]["metrics"][0]["value"]
        self.assertEqual(value, 42.2)

    def test_similar_cases_question_skips_fast_path(self) -> None:
        """相似个例路由：预检证据充分也不走 fast_path，应进入 Deep Agent 图并委派。"""
        retrieval = MagicMock()
        retrieval.retrieve.return_value = _fake_result([_case("介休樊王")])
        qa = _FakeQa()
        pg_agent = MagicMock()
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "smart_case_match_agent",
                    "description": "匹配晋南暴雨相似个例",
                }, "id": "t"}],
            ),
            ToolMessage(
                content=json.dumps({"cases": [_case("介休樊王").to_dict()]}, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="推荐该个例作为晋南暴雨的相似参考。"),
        ]}
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
        )
        response = supervisor.answer("这次晋南暴雨有没有类似的历史过程可以参考？")

        # 未走 fast_path：Deep Agent 图被调用，且产生了 smart_case_match_agent 委派。
        deep_agent.invoke.assert_called_once()
        self.assertEqual(response["termination_reason"], "completed")
        delegate_records = [r for r in response["agent_runs"] if r.get("type") == "delegate"]
        self.assertEqual(delegate_records[0]["agent"], "smart_case_match_agent")

    def test_similar_cases_fast_hits_not_internal_error(self) -> None:
        """相似个例 + 预检命中（非空 dict filters）：不得 internal_error，pg_agent 收到 dict 形态 filters。

        说明：回归 dispatch_pg 把 fast.filters（QueryFilters.to_dict() 产物，恒非空 dict）
        误当作 QueryFilters 调用 to_dict() 导致 AttributeError 的缺陷；修复后应正常进入
        Deep 委派，pg_agent 任务上下文中的 filters 保持 dict 契约（pg_agent 入口
        filters_from_dict 只吃 dict）。
        """
        retrieval = MagicMock()
        retrieval.retrieve.return_value = _fake_result([_case("介休樊王")])
        qa = _FakeQa()
        captured: dict = {}
        pg_agent = MagicMock()

        def _pg_run(task):
            captured["filters"] = task.context.get("filters")
            return ResultMessage(
                task_id=task.task_id, agent_id="pg_agent",
                status=SubAgentStatus.COMPLETED,
                evidence={"cases": [_case("介休樊王").to_dict()]},
                reflection="预检命中",
                stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
            )

        pg_agent.run.side_effect = _pg_run
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(content="已委派 smart_case_match_agent 完成相似匹配。"),
        ]}
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
        )
        response = supervisor.answer("这次晋南暴雨有没有类似的历史过程可以参考？")
        # 修复前：dispatch_pg 抛 AttributeError → 两级降级 → internal_error。
        self.assertNotEqual(response["termination_reason"], "internal_error")
        # pg_agent 收到 dict 形态 filters，且 disasters 为空列表（QueryFilters().to_dict() 产物）。
        self.assertIsInstance(captured["filters"], dict)
        self.assertEqual(captured["filters"]["disasters"], [])

    def test_in_kb_process_downgraded_not_delegated_similar_match(self) -> None:
        """3 修复：库内已有过程（带日期锚点且预检命中）应降级为库内分析，不委派相似个例匹配。

        说明：LLM 兜底分类器把"分析一下7月28日强对流天气过程"误判为相似个例，
        但 fast 预检 PG 精确命中库内个例（reference_cases 非空）且问题带日期锚点，
        supervisor 应把 route 降级为 agent_loop，主 Agent 不再收到相似委派提示。
        """
        retrieval = MagicMock()
        target = _case("介休樊王")  # 2025-07-28~31 高温个例（库内已有）
        similar_other = CaseEvidence(
            case_id="c-similar-2021",
            case_code="2021-07-10",
            title="2021年7月相似高温过程",
            start_date=date(2021, 7, 10),
            end_date=date(2021, 7, 12),
            disasters=("高温",),
            regions=("山西",),
        )
        retrieval.retrieve.return_value = RetrievalResult(
            question="q",
            route="similar_cases",
            filters=QueryFilters().to_dict(),
            reference_cases=[target],
            cases=[similar_other],
        )
        qa = _FakeQa()
        pg_agent = MagicMock()
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [AIMessage(content="库内分析完成。")]}
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
        )
        # 模拟 LLM 兜底分类器误判：分析类问题被升级为相似个例路由。
        supervisor._classify_similar_intent = MagicMock(return_value=True)
        response = supervisor.answer("帮我分析一下2025年7月28日强对流天气过程")

        self.assertEqual(response["termination_reason"], "completed")
        # 库内存在性门禁生效：route 降级为 agent_loop，记录降级来源。
        self.assertEqual(response["slots"]["route"], "agent_loop")
        self.assertEqual(response["slots"]["similar_intent_source"], "in_kb_downgraded")
        # 主 Agent 不应委派 smart_case_match_agent。
        delegate_records = [
            r for r in response["agent_runs"] if r.get("type") == "delegate"
        ]
        self.assertFalse(
            any(r.get("agent") == "smart_case_match_agent" for r in delegate_records)
        )
        # 相似候选（cases）不应污染库内分析证据：仅保留预检命中的库内个例。
        case_ids = [c["case_id"] for c in response["cases"]]
        self.assertIn(target.case_id, case_ids)
        self.assertNotIn(similar_other.case_id, case_ids)
    def test_memory_kb_ref_downgraded_not_delegated_similar_match(self) -> None:
        """P1 修复：跨轮记忆已定位库内个例（knowledge_case）时，即使预检无 reference_cases，
        也应降级为库内分析，不委派相似个例匹配。

        说明：无年份/灾种锚点时 prepass 无法命中库内个例（reference_cases 为空），
        但上一轮记忆白名单明确指向库内个例，supervisor 应据此降级 agent_loop。
        """
        retrieval = MagicMock()
        # 预检无库内命中（reference_cases 为空），模拟"无年份/灾种锚点"场景。
        retrieval.retrieve.return_value = RetrievalResult(
            question="q",
            route="similar_cases",
            filters=QueryFilters().to_dict(),
            reference_cases=[],
            cases=[],
        )
        qa = _FakeQa()
        qa = _FakeQa()
        # 预检 PG 命中记忆白名单内库内个例（1-3 日雨雪天气过程）。
        target = CaseEvidence(
            case_id="ebd9e9ef-b16e-4a9c-b7aa-3375da667b8a",
            case_code="2025-03-01",
            title="1-3 日雨雪天气过程",
            start_date=date(2025, 3, 1),
            end_date=date(2025, 3, 3),
            disasters=("雨雪", "大风"),
            regions=("山西",),
        )
        pg_agent = MagicMock()
        pg_agent.run.return_value = ResultMessage(
            task_id="pg", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"cases": [target.to_dict()]},
            reflection="预检命中",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [AIMessage(content="库内分析完成。")]}
        # 注入会话短期记忆：上一轮已定位库内个例（knowledge_case）。
        conv_factory = MagicMock()
        conv_factory.return_value.build_context.return_value = {
            "available_case_refs": [{
                "case_id": "ebd9e9ef-b16e-4a9c-b7aa-3375da667b8a",
                "title": "1-3 日雨雪天气过程",
                "reference_type": "knowledge_case",
            }],
        }
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
            conversation_memory=conv_factory,
        )
        response = supervisor.answer(
            "帮我分析一下这个灾害的实况信息，以及相应的数据指标",
            session_id="s-memory-kb",
        )

        self.assertEqual(response["termination_reason"], "completed")
        # 记忆门禁生效：route 降级为 agent_loop，来源标记为 memory_in_kb_downgraded。
        self.assertEqual(response["slots"]["route"], "agent_loop")
        self.assertEqual(
            response["slots"]["similar_intent_source"], "memory_in_kb_downgraded"
        )
        # 主 Agent 不应委派 smart_case_match_agent。
        delegate_records = [
            r for r in response["agent_runs"] if r.get("type") == "delegate"
        ]
        self.assertFalse(
            any(r.get("agent") == "smart_case_match_agent" for r in delegate_records)
        )

    def test_memory_kb_ref_downgraded_when_fast_missing(self) -> None:
        """P1 修复：检索异常（fast=None）时记忆门禁仍应独立生效降级。"""
        retrieval = MagicMock()
        retrieval.retrieve.side_effect = RuntimeError("retrieval down")
        qa = _FakeQa()
        qa = _FakeQa()
        # 预检 PG 命中记忆白名单内库内个例（1-3 日雨雪天气过程）。
        target = CaseEvidence(
            case_id="ebd9e9ef-b16e-4a9c-b7aa-3375da667b8a",
            case_code="2025-03-01",
            title="1-3 日雨雪天气过程",
            start_date=date(2025, 3, 1),
            end_date=date(2025, 3, 3),
            disasters=("雨雪", "大风"),
            regions=("山西",),
        )
        pg_agent = MagicMock()
        pg_agent.run.return_value = ResultMessage(
            task_id="pg", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"cases": [target.to_dict()]},
            reflection="预检命中",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [AIMessage(content="库内分析完成。")]}
        conv_factory = MagicMock()
        conv_factory.return_value.build_context.return_value = {
            "available_case_refs": [{
                "case_id": "ebd9e9ef-b16e-4a9c-b7aa-3375da667b8a",
                "title": "1-3 日雨雪天气过程",
                "reference_type": "knowledge_case",
            }],
        }
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
            conversation_memory=conv_factory,
        )
        response = supervisor.answer(
            "帮我分析一下这个灾害的实况信息，以及相应的数据指标",
            session_id="s-memory-kb-fail",
        )

        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(response["slots"]["route"], "agent_loop")
        self.assertEqual(
            response["slots"]["similar_intent_source"], "memory_in_kb_downgraded"
        )

    def test_memory_similar_ref_keeps_similar_route(self) -> None:
        """P1 边界：记忆引用为相似匹配结果（非 knowledge_case）时不应降级。"""
        retrieval = MagicMock()
        retrieval.retrieve.return_value = RetrievalResult(
            question="q",
            route="similar_cases",
            filters=QueryFilters().to_dict(),
            reference_cases=[],
            cases=[],
        )
        qa = _FakeQa()
        pg_agent = MagicMock()
        milvus_agent = MagicMock()
        object_agent = MagicMock()
        object_agent.run.return_value = ResultMessage(
            task_id="t", agent_id="object_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"images": []},
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 5},
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(content="已委派 smart_case_match_agent 完成相似匹配。"),
        ]}
        conv_factory = MagicMock()
        conv_factory.return_value.build_context.return_value = {
            "available_case_refs": [{
                "case_id": "c-similar-2021",
                "title": "2021年7月相似高温过程",
                "reference_type": "similar_match",
            }],
        }
        supervisor = SupervisorAgent(
            _settings(), retrieval, qa, pg_agent, milvus_agent, object_agent,
            budget=AgentBudget(max_seconds=60, max_steps=4, max_model_calls=5),
            deep_agent=deep_agent,
            conversation_memory=conv_factory,
        )
        response = supervisor.answer(
            "昨日出现了暴雨，帮我分析一下这个灾害",
            session_id="s-memory-similar",
        )

        # 相似匹配结果引用不应触发库内降级，保持相似个例管线。
        self.assertEqual(response["slots"]["route"], "similar_cases")
        self.assertNotEqual(
            response["slots"].get("similar_intent_source"), "memory_in_kb_downgraded"
        )

    def test_compose_similar_hint_memory_kb_ref_no_delegate(self) -> None:
        """P3 修复：存在库内记忆白名单/跨轮指代时，相似提示不再注入委派硬指令。"""
        from app.agents.supervisor.agent import _compose_similar_case_hint

        # 库内记忆白名单 → 禁止委派。
        hint_kb = _compose_similar_case_hint({
            "route": "similar_cases",
            "memory_case_refs": [{"case_id": "x", "reference_type": "knowledge_case"}],
        })
        self.assertIn("禁止委派", hint_kb)
        self.assertNotIn("这是一个相似个例匹配任务", hint_kb)
        # 跨轮指代 → 禁止委派。
        hint_cross = _compose_similar_case_hint({
            "route": "similar_cases", "cross_turn_ref": True,
        })
        self.assertIn("禁止委派", hint_cross)
        self.assertNotIn("这是一个相似个例匹配任务", hint_cross)
        # 无记忆白名单 → 仍要求委派（真相似个例场景）。
        hint_plain = _compose_similar_case_hint({"route": "similar_cases"})
        self.assertIn("这是一个相似个例匹配任务", hint_plain)

    def test_city_level_with_station_location_upgrades_to_agent_loop(self) -> None:
        """市级问句即使指标带站点 location 也须升级 Agent 循环获取市级信息。"""
        pg_result = ResultMessage(
            task_id="pg", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"cases": [_case("介休樊王").to_dict()]},
            reflection="指标 location 仅为站点名，需原文补充市级归属",
            suggested_next="milvus_agent",
            stats={"model_calls": 0, "tool_calls": 2, "elapsed_ms": 10},
        )
        milvus_result = ResultMessage(
            task_id="mv", agent_id="milvus_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"chunks": [{
                "chunk_id": "chunk-1", "case_id": "c-2025-07-06",
                "case_code": "2025-07-06", "chunk_type": "weather_facts",
                "title": "过程特征及实况", "text": "最大值出现在运城永济蒲津渡",
                "score": 0.9, "seq": 1,
            }]},
            reflection="文本块命中市级信息",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 8},
        )
        supervisor, qa = self._build(
            _fake_result([_case("介休樊王")]),  # 快速路径带站点 location
            pg_result=pg_result,
            milvus_result=milvus_result,
        )
        response = supervisor.answer("2025年7月28日山西哪个市温度最高")
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(len(response["agent_runs"]), 3)  # PG + Milvus + Object
        chunks = qa.last_result.chunks
        self.assertTrue(any("运城" in chunk.text for chunk in chunks))

    def test_agent_loop_when_location_missing(self) -> None:
        """快速路径缺 location 时进入 agent 循环（PG 反思 + Milvus 升级）。"""
        pg_result = ResultMessage(
            task_id="pg", agent_id="pg_agent",
            status=SubAgentStatus.INSUFFICIENT,
            evidence={"cases": [_case().to_dict()]},
            reflection="结构化指标缺 location，需要原文",
            suggested_next="milvus_agent",
            stats={"model_calls": 0, "tool_calls": 2, "elapsed_ms": 10},
        )
        milvus_result = ResultMessage(
            task_id="mv", agent_id="milvus_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"chunks": [{
                "chunk_id": "chunk-1", "case_id": "c-2025-07-06",
                "case_code": "2025-07-06", "chunk_type": "weather_facts",
                "title": "过程特征及实况", "text": "最大值出现在永济蒲津渡",
                "score": 0.9, "seq": 1,
            }]},
            reflection="文本块命中相关原文",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 8},
        )
        supervisor, qa = self._build(
            _fake_result([_case()]),  # 快速路径：无 location
            pg_result=pg_result,
            milvus_result=milvus_result,
        )
        response = supervisor.answer("2025年7月28日山西哪个市温度最高")
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(len(response["agent_runs"]), 3)  # PG + Milvus + Object
        chunks = qa.last_result.chunks
        self.assertTrue(any("永济蒲津渡" in chunk.text for chunk in chunks))

    def test_budget_exceeded_degrade(self) -> None:
        """预算超限（截止时间 0 秒）时降级回确定性管线。"""
        settings = _settings()
        retrieval = MagicMock()
        retrieval.retrieve.return_value = _fake_result([_case()])
        qa = _FakeQa()
        supervisor = SupervisorAgent(
            settings, retrieval, qa,
            MagicMock(), MagicMock(), MagicMock(),
            # 用 -1 秒保证 elapsed > max_seconds 恒成立，避免依赖墙钟竞态。
            budget=AgentBudget(max_seconds=-1, max_steps=4, max_model_calls=5),
        )
        response = supervisor.answer("2025年7月28日山西哪个市温度最高")
        self.assertEqual(response["termination_reason"], "timeout")
        self.assertTrue(
            any("Agent 循环终止" in w for w in response["warnings"])
        )

    def test_count_question_skips_fast_path_and_runs_two_stage(self) -> None:
        """计数问题跳过快速路径：PG 计数 → Milvus 原文（case_ids 白名单）→ 合成。"""
        pg_result = ResultMessage(
            task_id="pg", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={
                "counts": {
                    "total": 6,
                    "groups": [{"key": "7", "count": 6, "dimension": "month"}],
                    "case_ids": ["c1", "c2"],
                },
                "cases": [_case().to_dict()],
            },
            reflection="PG 计数命中 6 个例",
            suggested_next="milvus_agent",
            stats={"model_calls": 0, "tool_calls": 2, "elapsed_ms": 10},
        )
        milvus_result = ResultMessage(
            task_id="mv", agent_id="milvus_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"chunks": [{
                "chunk_id": "chunk-1", "case_id": "c1",
                "case_code": "2025-07-01", "chunk_type": "weather_facts",
                "title": "7月过程 -> 实况描述", "text": "过程最大降水量303mm",
                "score": 0.9, "seq": 1,
            }]},
            reflection="文本块命中原文",
            stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 8},
        )
        supervisor, qa = self._build(
            _fake_result([]),  # 快速路径不参与（计数问题跳过）
            pg_result=pg_result,
            milvus_result=milvus_result,
        )
        response = supervisor.answer(
            "2025年7月山西发生了多少次灾害，分别是怎么个实况"
        )

        self.assertEqual(response["counts"]["total"], 6)
        self.assertEqual(response["termination_reason"], "completed")
        # PG 计数 + Milvus + Object 三阶段均执行。
        self.assertEqual(len(response["agent_runs"]), 3)
        self.assertEqual(qa.last_result.counts.total, 6)
        self.assertTrue(any("303mm" in chunk.text for chunk in qa.last_result.chunks))


if __name__ == "__main__":
    unittest.main()


