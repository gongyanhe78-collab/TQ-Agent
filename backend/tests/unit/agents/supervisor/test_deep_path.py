"""Supervisor Deep Agents 生产路径单元测试：短路、图委派与降级回退。"""

from __future__ import annotations

import json
import unittest
from datetime import date
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agents.protocol import ResultMessage, SubAgentStatus
from app.agents.supervisor import AgentBudget, BudgetTracker, SupervisorAgent
from app.agents.supervisor.agent import (
    _compose_deep_task,
    _extract_deep_evidence,
    _needs_deep_agent,
)
from app.core.config import Settings
from app.services.query.models import CaseEvidence, MetricEvidence, QueryFilters, RetrievalResult


def _deep_executed_messages(final: AIMessage) -> list:
    """构造"图内确有执行"的消息序列（write_todos 计划 + task 委派 + 工具证据 + 最终回答）。

    用途：既有"Deep 回答采纳/回退"用例原本只用单条裸 AIMessage 模拟图输出；
    方案 B 零执行兜底上线后，无工具调用的裸回答会被视为不可信而拦截，
    因此这些用例需带上真实的执行消息前缀，保持原断言意图不变。

    参数说明：
        final: 主 Agent 最终回答 AIMessage。
    返回：
        模拟 graph.invoke() 返回的完整消息列表。
    """
    return [
        AIMessage(
            content="",
            tool_calls=[{
                "name": "write_todos",
                "args": {"todos": [{"status": "in_progress", "content": "加载证据"}]},
                "id": "p",
            }],
        ),
        AIMessage(
            content="",
            tool_calls=[{
                "name": "task",
                "args": {"subagent_type": "pg_agent", "description": "加载个例证据"},
                "id": "t",
            }],
        ),
        ToolMessage(
            content=json.dumps({"cases": [_case_dict()]}, ensure_ascii=False),
            tool_call_id="t",
        ),
        final,
    ]


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _budget() -> AgentBudget:
    """构造宽松预算，避免测试中途触发预算终止。"""
    return AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20)


def _case_dict(case_id: str = "c1", title: str = "7月暴雨过程") -> dict:
    """构造 PG 返回的个例字典。"""
    return {
        "case_id": case_id,
        "case_code": "2025-07-01",
        "title": title,
        "start_date": "2025-07-02",
        "end_date": "2025-07-03",
        "disasters": ["暴雨"],
        "regions": ["山西"],
        "metrics": [],
    }


class _FakeQa:
    """模拟 QuestionAnswerAgent：支持 synthesize 与 synthesize_with_answer。"""

    def __init__(self) -> None:
        self.last_result = None

    def _response(self, result: RetrievalResult, answer: str, llm_used: bool, llm_status: str) -> dict:
        return {
            "question": result.question,
            "answer": answer,
            "route": result.route,
            "llm_used": llm_used,
            "llm_status": llm_status,
            "filters": result.filters,
            "reference_cases": [],
            "cases": [c.to_dict() for c in result.cases],
            "chunks": [c.to_dict() for c in result.chunks],
            "images": [],
            "citations": [],
            "warnings": list(result.warnings),
            "counts": result.counts.to_dict() if result.counts else None,
            "delegation_replies": list(result.delegation_replies),
            "matched_cases": list(result.matched_cases),
            "forecast_summary": dict(result.forecast_summary),
            "forecast_tips": list(result.forecast_tips),
        }

    def synthesize(self, result: RetrievalResult) -> dict:
        self.last_result = result
        return self._response(result, "确定性合成答案", False, "ok")

    def synthesize_with_answer(self, result: RetrievalResult, answer: str) -> dict:
        self.last_result = result
        return self._response(result, answer, True, "ok")

    def answer(self, question: str, filters=None, top_k: int = 10) -> dict:
        return self._response(
            RetrievalResult(question=question, route="degraded", filters={}),
            "降级回答",
            False,
            "ok",
        )


def _build_supervisor(deep_agent=None, pg_result=None, milvus_result=None):
    """构造 Supervisor 及 mock 依赖。"""
    settings = _settings()
    retrieval = MagicMock()
    retrieval.retrieve.return_value = RetrievalResult(
        question="q", route="hybrid",
        filters=QueryFilters().to_dict(),  # 真实形态：恒非空 dict，避免 falsy 掩盖类型缺陷
        warnings=[],
    )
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
        budget=_budget(),
        deep_agent=deep_agent,
    )
    return supervisor, qa


class TestDeepHelpers(unittest.TestCase):
    """模块级辅助函数。"""

    def test_needs_deep_agent(self) -> None:
        """纯结构化计数不需要深度编排，含实况/地点问句/多目标才需要。"""
        self.assertFalse(_needs_deep_agent({"location_question": False}, "2025年7月山西发生多少次灾害"))
        self.assertTrue(_needs_deep_agent({"location_question": False}, "2025年7月灾害分别是怎么个实况"))
        self.assertTrue(_needs_deep_agent({"location_question": True}, "2025年7月哪个市温度最高"))
        self.assertTrue(_needs_deep_agent(
            {"location_question": False, "multi_target": True},
            "2025年1月有几次灾害，跟7月的灾害次数有什么不同",
        ))
        # 即便问题文本未含深度触发词，multi_target 槽位也应强制深度编排。
        self.assertTrue(_needs_deep_agent(
            {"location_question": False, "multi_target": True},
            "2025年1月和7月的灾害次数",
        ))
        # 相似个例路由：即便问题文本未含深度触发词，也应强制深度编排并委派子 Agent。
        self.assertTrue(_needs_deep_agent(
            {"location_question": False, "route": "similar_cases"},
            "这次晋南暴雨有没有类似的历史过程",
        ))
        self.assertTrue(_needs_deep_agent(
            {"location_question": False, "route": "similar_cases"},
            "晋南暴雨相似个例参考",
        ))

    def test_extract_deep_evidence(self) -> None:
        """应从图输出消息中提取计划、委派与结构化证据。"""
        messages = [
            HumanMessage(content="任务"),
            AIMessage(
                content="",
                tool_calls=[{"name": "write_todos", "args": {"todos": [{"content": "统计"}]}, "id": "1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {"subagent_type": "milvus_agent", "description": "查原文"}, "id": "2"}],
            ),
            ToolMessage(
                content=json.dumps({"chunks": [{
                    "chunk_id": "chunk1", "case_id": "c1", "case_code": "2025-07-01",
                    "chunk_type": "summary", "title": "标题", "text": "原文", "score": 0.9, "seq": 0,
                }]}, ensure_ascii=False),
                tool_call_id="2",
            ),
            AIMessage(content="共发生 6 次灾害。"),
        ]
        plan_steps, delegation_runs, evidence = _extract_deep_evidence({"messages": messages})

        self.assertEqual(len(plan_steps), 1)
        self.assertEqual(plan_steps[0]["tool"], "write_todos")
        self.assertEqual(delegation_runs[0]["agent"], "milvus_agent")
        self.assertEqual(len(evidence["chunks"]), 1)
        self.assertEqual(evidence["chunks"][0]["chunk_id"], "chunk1")

    def test_extract_deep_evidence_task_reply_markdown(self) -> None:
        """TaskMessage 的 markdown 回复应并入 chunks（delegate_reply）并进 delegation_replies。"""
        from app.agents.supervisor.agent import _clip_delegate_reply, _delegate_reply_title

        messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "pg_agent",
                    "description": "请统计2025年7月山西省发生的灾害次数",
                }, "id": "t1"}],
            ),
            ToolMessage(
                content="根据 PostgreSQL 统计结果，2025年7月共发生 **6** 次灾害。",
                tool_call_id="t1",
            ),
            AIMessage(content="1月共发生 3 次灾害，7月共发生 6 次灾害。"),
        ]
        plan_steps, delegation_runs, evidence = _extract_deep_evidence({"messages": messages})

        # 委派记录保留原元信息。
        self.assertEqual(delegation_runs[0]["agent"], "pg_agent")
        self.assertIn("2025年7月", delegation_runs[0]["task"])
        # 回复进入 delegation_replies。
        self.assertEqual(len(evidence["delegation_replies"]), 1)
        self.assertEqual(evidence["delegation_replies"][0]["agent"], "pg_agent")
        self.assertIn("共发生 **6** 次灾害", evidence["delegation_replies"][0]["reply"])
        # 文本回复转为 delegate_reply 证据块。
        self.assertEqual(len(evidence["chunks"]), 1)
        chunk = evidence["chunks"][0]
        self.assertEqual(chunk["chunk_type"], "delegate_reply")
        self.assertEqual(chunk["chunk_id"], "delegate:pg_agent:1")
        self.assertEqual(chunk["score"], 1.0)
        self.assertIn("2025年7月", chunk["text"])
        # 标题带目标月份。
        self.assertEqual(
            _delegate_reply_title("pg_agent", "请统计2025年7月山西省发生的灾害次数"),
            "子Agent回复：pg_agent（2025年7月）",
        )
        # 裁剪函数：超长保留头尾（中间截断），避免丢失尾部关键数值。
        long_text = "段落一。\n\n" + "很长" * 2000 + "\n\n尾部数值 46.8℃。"
        clipped = _clip_delegate_reply(long_text, max_chars=100)
        self.assertTrue(clipped.startswith("段落一。"))
        self.assertIn("已截断", clipped)
        self.assertIn("46.8℃", clipped)
        self.assertLessEqual(len(clipped), 130)

    def test_extract_deep_evidence_task_reply_echo_skipped(self) -> None:
        """回复文本 == 委派任务文本时视为未回复，不进证据与委派回复。"""
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "pg_agent",
                    "description": "请统计2025年7月灾害次数",
                }, "id": "t1"}],
            ),
            ToolMessage(
                content="请统计2025年7月灾害次数",
                tool_call_id="t1",
            ),
            AIMessage(content="完成"),
        ]
        _plan, delegation_runs, evidence = _extract_deep_evidence({"messages": messages})

        self.assertEqual(len(delegation_runs), 1)
        self.assertEqual(evidence["delegation_replies"], [])
        self.assertEqual(evidence["chunks"], [])

    def test_extract_deep_evidence_task_json_reply_not_duplicated(self) -> None:
        """task 返回 JSON 结构化证据时走既有路径，不额外生成 delegate_reply 块。"""
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "pg_agent",
                    "description": "统计7月",
                }, "id": "t1"}],
            ),
            ToolMessage(
                content=json.dumps({
                    "total": 6,
                    "case_ids": ["c1"],
                    "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
                }, ensure_ascii=False),
                tool_call_id="t1",
            ),
            AIMessage(content="共发生 6 次灾害。"),
        ]
        _plan, _runs, evidence = _extract_deep_evidence({"messages": messages})

        # 委派回复仍记录（展示用），但只生成一条 JSON 结构化证据，不重复 chunks。
        self.assertEqual(len(evidence["delegation_replies"]), 1)
        self.assertEqual(evidence["counts"]["total"], 6)
        self.assertEqual(evidence["chunks"], [])


    def test_compose_deep_task_includes_whitelist(self) -> None:
        """任务文本应包含确定性预检摘要与个例白名单。"""
        from app.agents.supervisor.state import AgentState
        from app.services.query.models import CountEvidence, CountGroup
        state = AgentState(
            question="q", slots={"count_question": True},
            counts=CountEvidence(
                total=6,
                case_ids=["c1", "c2"],
                groups=[CountGroup(key="暴雨", count=3, dimension="disaster")],
            ),
        )
        text = _compose_deep_task("2025年7月山西多少次灾害", state)

        self.assertIn("共命中 6 个灾害个例", text)
        self.assertIn("c1,c2", text)
        self.assertIn("暴雨 3次", text)

    def test_compose_deep_task_lists_many_cases_with_note(self) -> None:
        """超过展示上限的预检个例应给出“另有 N 个未列出”提示，避免主 Agent 漏看。"""
        from app.agents.supervisor.state import AgentState
        from app.services.query.models import CaseEvidence
        from app.services.query.qa_evidence import MAX_CASES_IN_CONTEXT
        cases = [
            CaseEvidence(
                case_id=f"c-{index}",
                case_code=f"2025-0{index}-01",
                title=f"灾害过程{index}",
                start_date=None,
                end_date=None,
            )
            for index in range(1, 20)
        ]
        state = AgentState(question="q", slots={}, cases=cases)
        text = _compose_deep_task("山西发生了多少次灾害", state)
        hidden = len(cases) - MAX_CASES_IN_CONTEXT
        self.assertIn(f"另有 {hidden} 个未列出，共 {len(cases)} 个", text)
        # 白名单仍携带全部 case_ids，主 Agent 可按 id 取详情。
        self.assertIn("c-19", text)

    def test_compose_deep_task_includes_comparison_hint(self) -> None:
        """多目标问题的任务文本应包含第二目标时间窗提示。"""
        from app.agents.supervisor.state import AgentState
        state = AgentState(
            question="q",
            slots={
                "multi_target": True,
                "comparison_start_date": "2025-07-01",
                "comparison_end_date": "2025-07-31",
                "comparison_start_month_day": 701,
                "comparison_end_month_day": 731,
            },
        )
        text = _compose_deep_task("2025年1月有几次灾害，跟7月的灾害次数有什么不同", state)

        self.assertIn("多目标比较问题", text)
        self.assertIn("2025-07-01 ~ 2025-07-31", text)
        self.assertIn("write_todos", text)

    def test_compose_deep_task_no_hint_for_plain_count(self) -> None:
        """普通计数问题的任务文本不应包含多目标提示。"""
        from app.agents.supervisor.state import AgentState
        state = AgentState(question="q", slots={"multi_target": False})
        text = _compose_deep_task("2025年7月山西发生了多少次灾害", state)

        self.assertNotIn("多目标比较问题", text)

    def test_compose_deep_task_includes_similar_case_hint(self) -> None:
        """相似个例路由的任务文本应包含委派 smart_case_match_agent 的提示。"""
        from app.agents.supervisor.state import AgentState
        state = AgentState(question="q", slots={"route": "similar_cases"})
        text = _compose_deep_task("这次晋南暴雨有没有类似的历史过程", state)

        self.assertIn("相似个例匹配任务", text)
        self.assertIn("smart_case_match_agent", text)
        self.assertIn("write_todos", text)

    def test_compose_deep_task_no_similar_hint_for_plain(self) -> None:
        """非相似个例路由的任务文本不应包含强制的相似个例委派指令。

        M1 起，_compose_deep_task 会无条件注入"子 Agent 触发场景"指南（其中
        提及 smart_case_match_agent 供主 Agent 语义判断），但非相似个例路由
        不应包含"这是一个相似个例匹配任务"的强制委派提示。
        """
        from app.agents.supervisor.state import AgentState
        state = AgentState(question="q", slots={"route": "hybrid"})
        text = _compose_deep_task("晋南暴雨实况", state)

        self.assertNotIn("这是一个相似个例匹配任务", text)
        self.assertIn("smart_case_match_agent", text)
        self.assertIn("子 Agent 触发场景", text)

    def test_compose_deep_task_in_kb_downgrade_no_similar_hint(self) -> None:
        """3 修复：库内降级（route=agent_loop + similar_downgrade_reason）的任务文本
        不应含强制相似委派提示，且触发指南应注明"仅当预检未命中才委派"。"""
        from app.agents.supervisor.state import AgentState
        state = AgentState(
            question="q",
            slots={
                "route": "agent_loop",
                "similar_intent_source": "in_kb_downgraded",
                "similar_downgrade_reason": "预检已命中知识库个例",
            },
        )
        text = _compose_deep_task("帮我分析一下7月28日强对流天气过程", state)

        self.assertNotIn("这是一个相似个例匹配任务", text)
        self.assertIn("子 Agent 触发场景", text)
        # 收紧后的触发指南：只有"不在库中"的新过程才允许委派 smart_case_match_agent。
        self.assertIn("不在库中的当前/新发生灾害过程", text)
        self.assertIn("不要调用 smart_case_match_agent", text)

    def test_extract_deep_evidence_matched_cases(self) -> None:
        """委派返回的相似匹配结构化证据（matched_cases/forecast_*）应被识别。"""
        messages = [
            HumanMessage(content="任务"),
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "smart_case_match_agent",
                    "description": "匹配相似个例",
                }, "id": "t"}],
            ),
            ToolMessage(
                content=json.dumps({
                    "matched_cases": [{
                        "rank": 1, "case_id": "c1", "title": "7月暴雨",
                        "retrieval_score": 0.92,
                    }],
                    "forecast_summary": {"rain": "强降水持续"},
                    "forecast_tips": [{"title": "关注短时强降水", "content": "防山洪"}],
                }, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="推荐 c1 作为相似个例。"),
        ]
        _plan, delegation_runs, evidence = _extract_deep_evidence({"messages": messages})
        self.assertEqual(delegation_runs[0]["agent"], "smart_case_match_agent")
        self.assertEqual(len(evidence["matched_cases"]), 1)
        self.assertEqual(evidence["matched_cases"][0]["case_id"], "c1")
        self.assertEqual(evidence["forecast_summary"]["rain"], "强降水持续")
        self.assertEqual(len(evidence["forecast_tips"]), 1)

    def test_extract_deep_evidence_records_tool_calls(self) -> None:
        """M6：主 Agent 直接工具调用应记录为 agent_runs（type=tool）。"""
        messages = [
            HumanMessage(content="任务"),
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "milvus_search_chunks",
                    "args": {"question": "晋南暴雨", "case_ids": ["c1"], "top_k": 10},
                    "id": "t1",
                }],
            ),
            ToolMessage(content='{"chunks": []}', tool_call_id="t1"),
            AIMessage(content="完成。"),
        ]
        plan, runs, _evidence = _extract_deep_evidence({"messages": messages})
        tool_records = [r for r in runs if r.get("type") == "tool"]
        self.assertEqual(len(tool_records), 1)
        self.assertEqual(tool_records[0]["tool"], "milvus_search_chunks")
        self.assertEqual(tool_records[0]["args"]["question"], "晋南暴雨")

    def test_verify_similar_cases_skips_number_check(self) -> None:
        """相似个例宽松校验：相似度百分比不在证据集也应通过（check_numbers=False）。"""
        from app.services.query.qa import verify_answer_against_evidence
        from app.services.query.models import CountEvidence, CountGroup
        result = RetrievalResult(
            question="q", route="similar_cases", filters={},
            counts=CountEvidence(
                total=6,
                groups=[CountGroup(key="暴雨", count=3, dimension="disaster")],
            ),
        )
        answer = "本次过程与 7 月暴雨相似度 85%，共 6 次灾害过程。"
        # 宽松：跳过带单位数值断言（85 不在证据集），总量 6 在 counts.total 中。
        self.assertTrue(verify_answer_against_evidence(answer, result, check_numbers=False))
        # 严格：85 不在证据数值集 → 失败。
        self.assertFalse(verify_answer_against_evidence(answer, result, check_numbers=True))

    def test_needs_deep_agent_cross_turn_ref(self) -> None:
        """跨轮指代槽位应强制深度编排（即使问题文本无深度触发词）。"""
        # 用户问「上面2月份那次灾害」：cross_turn_ref=True 必须走 Deep 编排。
        self.assertTrue(_needs_deep_agent(
            {"location_question": False, "cross_turn_ref": True},
            "帮我详细分析一下上面2月份那次灾害",
        ))
        # 无跨轮指代、无其它深度信号时仍按文本判断。
        self.assertFalse(_needs_deep_agent(
            {"location_question": False, "cross_turn_ref": False},
            "2025年7月山西发生多少次灾害",
        ))

    def test_compose_deep_task_cross_turn_hard_whitelist(self) -> None:
        """跨轮指代时任务文本应以记忆白名单为唯一事实来源，不再输出 prepass 宽泛列表。"""
        from app.agents.supervisor.state import AgentState
        from app.services.query.models import CaseEvidence
        state = AgentState(
            question="q",
            slots={
                "cross_turn_ref": True,
                "memory_case_refs": [
                    {"case_id": "c1", "title": "2月5～8日寒潮大风过程"},
                    {"case_id": "c2", "title": "7月28日强对流天气过程"},
                ],
            },
            cases=[CaseEvidence(
                case_id="c9", case_code="2025-02-02", title="2月19～22日雨雪天气过程",
                start_date="2025-02-19", end_date="2025-02-22",
                disasters=("雨雪",), regions=("山西",),
            )],
        )
        text = _compose_deep_task("帮我详细分析一下上面2月份那次灾害", state)
        # 强制白名单段：只含记忆 refs，prepass 宽泛列表（含 2.19 的 c9）不再出现。
        self.assertIn("【上一轮指代个例（强制白名单）】", text)
        self.assertIn("强制白名单 case_ids：c1,c2", text)
        self.assertIn("禁止按日期窗/灾种重新全库检索", text)
        self.assertNotIn("2月19～22日雨雪天气过程", text)
        self.assertNotIn("已定位个例：", text)

    def test_compose_deep_task_cross_turn_without_memory_falls_back(self) -> None:
        """跨轮指代但无记忆白名单时回退原逻辑（prepass 白名单仍输出）。"""
        from app.agents.supervisor.state import AgentState
        from app.services.query.models import CaseEvidence
        state = AgentState(
            question="q",
            slots={"cross_turn_ref": True, "memory_case_refs": []},
            cases=[CaseEvidence(
                case_id="c1", case_code="2025-07-01", title="7月暴雨过程",
                start_date="2025-07-02", end_date="2025-07-03",
                disasters=("暴雨",), regions=("山西",),
            )],
        )
        text = _compose_deep_task("帮我分析一下上面那次灾害", state)
        self.assertNotIn("强制白名单", text)
        self.assertIn("已定位个例：", text)
        self.assertIn("个例白名单 case_ids：c1", text)


class TestConverters(unittest.TestCase):
    """case_from_dict 应兼容两种灾种形态（字符串列表与字典列表）。"""

    def test_case_from_dict_handles_dict_disasters(self) -> None:
        """_attach_children 形态的灾种字典列表应提取 name，避免判定失效。"""
        from app.agents.supervisor.converters import case_from_dict
        case = case_from_dict({
            "case_id": "c1",
            "case_code": "2025-07-01",
            "title": "7月暴雨过程",
            "start_date": "2025-07-02",
            "end_date": "2025-07-03",
            "disasters": [
                {"name": "暴雨", "is_primary": True},
                {"name": "大风", "is_primary": False},
            ],
            "regions": ["山西"],
            "metrics": [],
        })

        self.assertIn("暴雨", case.disasters)
        self.assertIn("大风", case.disasters)
        self.assertNotIn("{'name': '暴雨'", case.disasters)

    def test_case_from_dict_handles_string_disasters(self) -> None:
        """to_dict() 形态的字符串灾种列表应保持兼容。"""
        from app.agents.supervisor.converters import case_from_dict
        case = case_from_dict({
            "case_id": "c1",
            "case_code": "2025-07-01",
            "title": "7月暴雨过程",
            "start_date": "2025-07-02",
            "end_date": "2025-07-03",
            "disasters": ["暴雨", "大风"],
            "regions": ["山西"],
            "metrics": [],
        })

        self.assertEqual(case.disasters, ("暴雨", "大风"))


class TestDeepRunPath(unittest.TestCase):
    """_run_deep_agent 的短路、图委派与降级回退。"""

    def _pg_result(self) -> ResultMessage:
        """构造 PG 预检结果（cases + counts）。"""
        return ResultMessage(
            task_id="pg1", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={
                "cases": [_case_dict()],
                "counts": {
                    "total": 6,
                    "case_ids": ["c1"],
                    "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
                },
            },
            stats={"model_calls": 1, "tool_calls": 1, "elapsed_ms": 10},
        )

    def _count_slots(self) -> dict:
        """构造纯计数槽位。"""
        return {
            "count_question": True,
            "group_by": ["disaster"],
            "disasters": [],
            "regions": ["山西"],
            "year": 2025,
            "start_date": None,
            "end_date": None,
            "start_month_day": 701,
            "end_month_day": 731,
            "metric_codes": [],
            "location_question": False,
            "location_level": "",
            "route": "structured_cases",
        }

    def test_shortcircuit_pure_count_no_graph_invoke(self) -> None:
        """纯计数问题：确定性预检后直接合成，不调用 Deep Agent 图。"""
        deep_agent = MagicMock()
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "2025年7月山西发生了多少次灾害",
            None, 10, self._count_slots(), None, tracker,
        )

        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(response["counts"]["total"], 6)
        deep_agent.invoke.assert_not_called()

    def test_comparison_question_does_not_shortcircuit(self) -> None:
        """多目标比较问题：即使确定性预检充分也不短路，应调用图拆任务。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "write_todos", "args": {"todos": [
                    {"content": "统计1月"},
                    {"content": "统计7月"},
                    {"content": "对比"},
                ]}, "id": "p"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {"subagent_type": "pg_agent", "description": "统计1月"}, "id": "t"}],
            ),
            ToolMessage(
                content=json.dumps({"counts": {
                    "total": 6,
                    "case_ids": ["c1"],
                    "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
                }}, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="1月共 3 次，7月共 6 次，7月更多。"),
        ]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        comparison_slots = dict(self._count_slots())
        comparison_slots.update({
            "multi_target": True,
            "comparison_start_date": "2025-07-01",
            "comparison_end_date": "2025-07-31",
            "comparison_start_month_day": 701,
            "comparison_end_month_day": 731,
        })

        response = supervisor._run_deep_agent(
            "2025年1月有几次灾害，跟7月的灾害次数有什么不同",
            None, 10, comparison_slots, None, tracker,
        )

        # 未走确定性短路：图被调用，且写入了 write_todos 计划。
        deep_agent.invoke.assert_called_once()
        self.assertEqual(response["termination_reason"], "completed")
        plan_records = [r for r in response["agent_runs"] if r.get("type") == "plan"]
        self.assertTrue(plan_records)
        self.assertEqual(plan_records[0]["tool"], "write_todos")

    def test_similar_cases_question_does_not_shortcircuit(self) -> None:
        """相似个例路由：即使确定性预检充分也不短路，应调用图并委派 smart_case_match_agent。"""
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
                content=json.dumps({"cases": [_case_dict()]}, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="推荐 c1 作为晋南暴雨的相似个例。"),
        ]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        similar_slots = {
            "count_question": False,
            "group_by": [],
            "disasters": ["暴雨"],
            "regions": ["晋南"],
            "year": None,
            "start_date": None,
            "end_date": None,
            "start_month_day": None,
            "end_month_day": None,
            "metric_codes": [],
            "location_question": False,
            "location_level": "",
            "route": "similar_cases",
        }

        response = supervisor._run_deep_agent(
            "这次晋南暴雨有没有类似的历史过程可以参考？",
            None, 10, similar_slots, None, tracker,
        )

        # 未走确定性短路：图被调用，且产生了 smart_case_match_agent 委派记录。
        deep_agent.invoke.assert_called_once()
        self.assertEqual(response["termination_reason"], "completed")
        delegate_records = [r for r in response["agent_runs"] if r.get("type") == "delegate"]
        self.assertEqual(delegate_records[0]["agent"], "smart_case_match_agent")

    def test_invokes_graph_for_detail_question(self) -> None:
        """含“实况”的多步问题：预检后调用图，合并委派证据并产出回答。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {"subagent_type": "milvus_agent", "description": "查原文"}, "id": "t"}],
            ),
            ToolMessage(
                content=json.dumps({"chunks": [{
                    "chunk_id": "chunk1", "case_id": "c1", "case_code": "2025-07-01",
                    "chunk_type": "summary", "title": "标题", "text": "原文 34.5m/s", "score": 0.9, "seq": 0,
                }]}, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="共发生 6 次灾害，暴雨 3 次。"),
        ]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "2025年7月山西发生了多少次灾害，分别是怎么个实况",
            None, 10, self._count_slots(), None, tracker,
        )

        deep_agent.invoke.assert_called_once()
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(response["counts"]["total"], 6)
        self.assertEqual(len(response["chunks"]), 1)
        delegate_records = [r for r in response["agent_runs"] if r.get("type") == "delegate"]
        self.assertEqual(delegate_records[0]["agent"], "milvus_agent")

    def test_delegation_replies_flow_into_result(self) -> None:
        """委派回复应进入 result（delegation_replies）并转成 delegate_reply 证据块。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "pg_agent",
                    "description": "请统计2025年1月山西省发生的灾害次数",
                }, "id": "t1"}],
            ),
            ToolMessage(
                content="根据 PostgreSQL 统计结果，2025年1月共发生 **3** 次灾害。",
                tool_call_id="t1",
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "pg_agent",
                    "description": "请统计2025年7月山西省发生的灾害次数",
                }, "id": "t2"}],
            ),
            ToolMessage(
                content="根据 PostgreSQL 统计结果，2025年7月共发生 **6** 次灾害。",
                tool_call_id="t2",
            ),
            AIMessage(content="2025年1月共发生 3 次灾害，7月共发生 6 次灾害，7月更多。"),
        ]}
        supervisor, qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        comparison_slots = dict(self._count_slots())
        comparison_slots.update({
            "multi_target": True,
            "comparison_start_date": "2025-07-01",
            "comparison_end_date": "2025-07-31",
            "comparison_start_month_day": 701,
            "comparison_end_month_day": 731,
        })

        response = supervisor._run_deep_agent(
            "2025年1月有几次灾害，跟7月的灾害次数有什么不同",
            None, 10, comparison_slots, None, tracker,
        )

        # 委派回复透传到响应与 qa 拿到的检索结果。
        self.assertEqual(len(response["delegation_replies"]), 2)
        self.assertEqual(len(qa.last_result.delegation_replies), 2)
        self.assertEqual(qa.last_result.delegation_replies[1]["agent"], "pg_agent")
        self.assertIn("2025年7月", qa.last_result.delegation_replies[1]["reply"])
        # 文本回复成为 delegate_reply 证据块。
        delegate_chunks = [
            c for c in response["chunks"] if c.get("chunk_type") == "delegate_reply"
        ]
        self.assertEqual(len(delegate_chunks), 2)
        # 校验通过：多窗口总量都在证据集合中，deep 回答被采纳。
        self.assertTrue(response["llm_used"])
        self.assertIn("7月共发生 6 次灾害", response["answer"])


    def test_deep_synthesize_keeps_final_answer_when_unverified(self) -> None:
        """M4/B-2：Deep 图 final_answer 未通过校验时保留原文并追加 warning，不丢弃。"""
        deep_agent = MagicMock()
        # 回答里 999mm 既不在证据也不在问题里 → 严格校验失败（route=hybrid）。
        deep_agent.invoke.return_value = {"messages": _deep_executed_messages(
            AIMessage(content="最大降水量 999mm，需防范山洪 [P1]"),
        )}
        supervisor, qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        slots = dict(self._count_slots())
        slots["route"] = "hybrid"

        response = supervisor._run_deep_agent(
            "2025年7月山西暴雨实况", None, 10, slots, None, tracker,
        )

        # 保留 final_answer（不再退回 fallback），并追加 warning。
        self.assertIn("999mm", response["answer"])
        self.assertIn("未通过证据数值校验", response["warnings"][0])
        self.assertIsNotNone(qa.last_result)

    def test_task_echo_is_rejected_and_falls_back_to_synthesize(self) -> None:
        """模型把委派任务文本原样返回时应视为未回答，走证据约束合成。"""
        from app.agents.supervisor.state import AgentState
        from app.services.query.models import CountEvidence, CountGroup

        deep_agent = MagicMock()
        supervisor, qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        # 模型“回声”：把实际收到的委派任务原样返回，确保与内部 task_text 完全一致。
        def _echo(inputs: dict) -> dict:
            return {"messages": [AIMessage(content=str(inputs["messages"][0].content))]}
        deep_agent.invoke.side_effect = _echo

        response = supervisor._run_deep_agent(
            "2025年7月山西发生了多少次灾害，分别是怎么个实况",
            None, 10, self._count_slots(), None, tracker,
        )

        # 回声被拒绝 → 走 qa.synthesize 证据约束合成，不用回声任务文本。
        self.assertFalse(response["llm_used"])
        self.assertEqual(response["answer"], "确定性合成答案")
        self.assertIsNotNone(qa.last_result)

    def test_fallback_to_loop_on_graph_error(self) -> None:
        """图调用异常（如网络不可用）时回退确定性 Agent 循环，服务不挂。"""
        deep_agent = MagicMock()
        deep_agent.invoke.side_effect = RuntimeError("network down")
        supervisor, _qa = _build_supervisor(
            deep_agent=deep_agent,
            pg_result=self._pg_result(),
            milvus_result=ResultMessage(
                task_id="m1", agent_id="milvus_agent",
                status=SubAgentStatus.COMPLETED,
                evidence={"chunks": []},
                stats={"model_calls": 1, "tool_calls": 1, "elapsed_ms": 8},
            ),
        )
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "2025年7月山西发生了多少次灾害，分别是怎么个实况",
            None, 10, self._count_slots(), None, tracker,
        )

        # 确定性循环路径：PG 预检 + 循环内 PG 重跑均已完成。
        self.assertEqual(response["termination_reason"], "completed")
        self.assertTrue(any(r.get("agent_id") == "pg_agent" for r in response["agent_runs"]))

    def _similar_slots(self) -> dict:
        """构造相似个例槽位。"""
        return {
            "count_question": False, "group_by": [],
            "disasters": ["暴雨"], "regions": ["晋南"],
            "year": None, "start_date": None, "end_date": None,
            "start_month_day": None, "end_month_day": None,
            "metric_codes": [], "location_question": False, "location_level": "",
            "route": "similar_cases",
        }

    def test_similar_cases_matched_cases_flow_into_response(self) -> None:
        """A-3：委派返回 matched_cases 后应结构化透传到最终响应。"""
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
                content=json.dumps({
                    "matched_cases": [{
                        "rank": 1, "case_id": "c1", "title": "7月暴雨过程",
                        "retrieval_score": 0.92,
                    }],
                    "forecast_summary": {"rain": "强降水持续"},
                    "forecast_tips": [{"title": "关注短时强降水", "content": "防山洪"}],
                }, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="推荐 c1 作为晋南暴雨的相似个例，相似度 92%。"),
        ]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "这次晋南暴雨有没有类似的历史过程可以参考？",
            None, 10, self._similar_slots(), None, tracker,
        )

        # A-3：matched_cases / forecast_summary / forecast_tips 结构化透传。
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(len(response["matched_cases"]), 1)
        self.assertEqual(response["matched_cases"][0]["case_id"], "c1")
        self.assertEqual(response["forecast_summary"]["rain"], "强降水持续")
        self.assertEqual(len(response["forecast_tips"]), 1)
        # B-1：相似个例路由跳过数值断言，Deep 回答（含 92%）被采纳。
        self.assertTrue(response["llm_used"])
        self.assertIn("92%", response["answer"])

    def test_similar_cases_deep_answer_with_scores_is_adopted(self) -> None:
        """B-1：similar_cases 路由下 Deep 回答含证据外的相似度分数仍被采纳。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": _deep_executed_messages(
            AIMessage(content="本次晋南暴雨与 2025 年 7 月暴雨过程相似度 85%。"),
        )}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "这次晋南暴雨有没有类似的历史过程可以参考？",
            None, 10, self._similar_slots(), None, tracker,
        )

        # 走 synthesize_with_answer：llm_used=True 且 answer 是 Deep 回答（含 85%）。
        self.assertEqual(response["termination_reason"], "completed")
        self.assertTrue(response["llm_used"])
        self.assertIn("85%", response["answer"])


    def test_cross_turn_narrows_evidence_to_whitelist(self) -> None:
        """跨轮指代时 fast/prepass 证据包收窄到记忆白名单内个例（2.19 不进合成）。"""
        from app.services.query.models import (
            CaseEvidence, ChunkEvidence, ImageEvidence, RetrievalResult,
        )
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [AIMessage(content="分析完成。")]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        fast = RetrievalResult(
            question="q", route="hybrid", filters=QueryFilters().to_dict(),
            cases=[
                CaseEvidence(case_id="c1", case_code="2025-02-01", title="2月5~8日寒潮大风", start_date="2025-02-05", end_date="2025-02-08", disasters=("寒潮",), regions=("山西",)),
                CaseEvidence(case_id="c2", case_code="2025-02-02", title="2月19~22日雨雪", start_date="2025-02-19", end_date="2025-02-22", disasters=("雨雪",), regions=("山西",)),
            ],
            chunks=[
                ChunkEvidence(chunk_id="k1", case_id="c1", case_code="2025-02-01", chunk_type="summary", title="t", text="x", score=0.9, seq=0),
                ChunkEvidence(chunk_id="k2", case_id="c2", case_code="2025-02-02", chunk_type="summary", title="t", text="y", score=0.8, seq=0),
            ],
            images=[
                ImageEvidence(image_id="i1", case_id="c1", image_type="wind", caption="c", object_bucket="b", object_key="k", disasters=(), url=""),
                ImageEvidence(image_id="i2", case_id="c2", image_type="precipitation", caption="c", object_bucket="b", object_key="k", disasters=(), url=""),
            ],
        )
        slots = {
            "count_question": False,
            "group_by": [],
            "disasters": [], "regions": [],
            "year": None, "start_date": None, "end_date": None,
            "start_month_day": None, "end_month_day": None,
            "metric_codes": [], "location_question": False, "location_level": "",
            "route": "hybrid",
            "cross_turn_ref": True,
            "memory_case_refs": [{"case_id": "c1", "title": "2月5~8日寒潮大风"}],
        }
        response = supervisor._run_deep_agent(
            "帮我详细分析一下上面2月份那次灾害",
            None, 10, slots, fast, tracker,
        )
        # 图被调用，且证据包只保留白名单 c1。
        deep_agent.invoke.assert_called_once()
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual({c["case_id"] for c in response["cases"]}, {"c1"})
        self.assertEqual({k["case_id"] for k in response["chunks"]}, {"c1"})
        # _FakeQa 的 response["images"] 固定为空，改为断言真正传给合成器的证据包
        # （_qa.last_result.images）已被收窄到白名单 c1。
        self.assertEqual({i.case_id for i in _qa.last_result.images}, {"c1"})
    def test_deep_synthesize_weak_answer_falls_back_to_synthesize(self) -> None:
        """P1-2：主 Agent 最后回答过短且无任何证据引用时，回退证据约束合成。"""
        deep_agent = MagicMock()
        # "已完成" 短且无数字/引用标记/标题，属于敷衍回答，不应直接透传。
        deep_agent.invoke.return_value = {"messages": _deep_executed_messages(
            AIMessage(content="已完成"),
        )}
        supervisor, qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        slots = dict(self._count_slots())
        slots["route"] = "hybrid"

        response = supervisor._run_deep_agent(
            "2025年7月山西暴雨实况", None, 10, slots, None, tracker,
        )

        self.assertFalse(response["llm_used"])
        self.assertEqual(response["answer"], "确定性合成答案")
        self.assertIn("过短", response["warnings"][0])
        self.assertIsNotNone(qa.last_result)

    def test_deep_synthesize_weak_answer_kept_for_similar_cases(self) -> None:
        """P1-2：相似个例路由跳过过弱兜底（B-1），短回答仍保留。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {
            "messages": _deep_executed_messages(
                AIMessage(content="参考历史相似个例，注意防范强降水引发的地质灾害"),
            ),
        }
        supervisor, qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        slots = self._similar_slots()

        response = supervisor._run_deep_agent(
            "当前暴雨过程与历史相似个例对比", None, 10, slots, None, tracker,
        )

        # 短回答（无数字）在 similar_cases 路由下仍走 synthesize_with_answer 保留。
        self.assertTrue(response["llm_used"])
        self.assertIn("参考历史相似个例", response["answer"])
        self.assertIsNotNone(qa.last_result)


if __name__ == "__main__":
    unittest.main()
class TestLlmIntentClassifier(unittest.TestCase):
    """M1：LLM 意图分类兜底（规则未命中时判断是否相似个例）。"""

    def _chat(self, need: bool) -> MagicMock:
        chat = MagicMock()
        chat.is_available.return_value = True
        chat.chat.return_value = {
            "content": '{"need_similar_case": %s, "reason": "当前事件+分析预警"}' % ("true" if need else "false"),
        }
        return chat

    def test_llm_classifier_upgrades_route(self) -> None:
        """规则未命中时，LLM 判定需要相似个例 → route 可升级为 similar_cases。"""
        from app.services.query.intent import parse_query_intent
        from app.agents.supervisor.dispatch import slots_from_intent

        settings = _settings()
        retrieval = MagicMock()
        retrieval.retrieve.return_value = RetrievalResult(
            question="q", route="hybrid", filters=QueryFilters().to_dict(), warnings=[],
        )
        qa = _FakeQa()
        supervisor = SupervisorAgent(
            settings, retrieval, qa, MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(),
            chat=self._chat(True),
        )
        # 规则层：该问题无显式相似词 → hybrid；LLM 分类判定需要 → 升级为 similar_cases。
        intent = parse_query_intent("帮我分析一下并作出预警")
        slots = slots_from_intent(intent)
        self.assertEqual(slots["route"], "hybrid")
        self.assertTrue(supervisor._classify_similar_intent("帮我分析一下并作出预警"))
        slots["route"] = "similar_cases"
        self.assertEqual(slots["route"], "similar_cases")

    def test_llm_classifier_false_keeps_hybrid(self) -> None:
        """LLM 判定不需要相似个例时保持原路由。"""
        settings = _settings()
        supervisor = SupervisorAgent(
            settings, MagicMock(), _FakeQa(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(),
            chat=self._chat(False),
        )
        self.assertFalse(supervisor._classify_similar_intent("帮我分析一下2025年7月的暴雨过程"))

    def test_llm_classifier_unavailable_falls_back(self) -> None:
        """模型不可用/解析失败时应返回 False（回退规则结果），不抛异常。"""
        chat = MagicMock()
        chat.is_available.return_value = False
        supervisor = SupervisorAgent(
            _settings(), MagicMock(), _FakeQa(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(),
            chat=chat,
        )
        self.assertFalse(supervisor._classify_similar_intent("帮我分析一下并作出预警"))
class TestStructuredReplyExtraction(unittest.TestCase):
    """M6 闭环：smart_case_match_agent 使用 response_format 返回结构化 JSON 时，
    _extract_deep_evidence 应把 report 作为可读回复展示，并把 matched_cases /
    forecast_summary / forecast_tips 透传到证据。"""

    def _messages(self) -> list:
        return [
            AIMessage(
                content="",
                tool_calls=[{"name": "task", "args": {
                    "subagent_type": "smart_case_match_agent",
                    "description": "匹配本次晋东南暴雨的相似个例",
                }, "id": "t"}],
            ),
            ToolMessage(
                content=json.dumps({
                    "report": "## 一、Top 3 历史个例\n\n| 排名 | 个例名称 | 日期 |\n| 1 | 7月暴雨 | 2025-07-07~09 |",
                    "matched_cases": [{
                        "rank": 1, "case_id": "c1", "title": "7月暴雨过程",
                        "retrieval_score": 0.92,
                    }],
                    "forecast_summary": {"main_risk": "地质灾害滞后"},
                    "forecast_tips": [{"title": "延长服务周期", "content": "48小时"}],
                    "warnings": ["向量服务降级"],
                }, ensure_ascii=False),
                tool_call_id="t",
            ),
            AIMessage(content="已完成相似个例匹配并输出研判报告。"),
        ]

    def _pg_result(self) -> ResultMessage:
        """构造 PG 预检结果（cases + counts），复用既有约定。"""
        return ResultMessage(
            task_id="pg1", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={
                "cases": [_case_dict()],
                "counts": {
                    "total": 6,
                    "case_ids": ["c1"],
                    "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
                },
            },
            stats={"model_calls": 1, "tool_calls": 1, "elapsed_ms": 10},
        )

    def _similar_slots(self) -> dict:
        """构造相似个例路由槽位。"""
        return {
            "count_question": False, "group_by": [],
            "disasters": ["暴雨"], "regions": ["山西"],
            "year": None, "start_date": None, "end_date": None,
            "start_month_day": None, "end_month_day": None,
            "metric_codes": [], "location_question": False, "location_level": "",
            "route": "similar_cases",
        }

    def test_structured_reply_report_and_matched_cases(self) -> None:
        """结构化回复：delegation_replies 用 report 展示，matched_cases 透传到证据。"""
        _plan, runs, evidence = _extract_deep_evidence({"messages": self._messages()})
        # 委派记录保留；可读回复取 report 字段。
        self.assertEqual(runs[0]["agent"], "smart_case_match_agent")
        self.assertEqual(len(evidence["delegation_replies"]), 1)
        self.assertIn("Top 3", evidence["delegation_replies"][0]["reply"])
        # 结构化字段透传。
        self.assertEqual(len(evidence["matched_cases"]), 1)
        self.assertEqual(evidence["matched_cases"][0]["case_id"], "c1")
        self.assertEqual(evidence["forecast_summary"]["main_risk"], "地质灾害滞后")
        self.assertEqual(len(evidence["forecast_tips"]), 1)
        # 结构化回复不重复生成 delegate_reply 文本块。
        self.assertFalse(any(chunk["chunk_type"] == "delegate_reply" for chunk in evidence["chunks"]))

    def test_structured_reply_through_deep_run(self) -> None:
        """端到端：_run_deep_agent 把结构化回复的 matched_cases 透传到最终响应。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": self._messages()}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        tracker = BudgetTracker(_budget())
        response = supervisor._run_deep_agent(
            "晋东南出现极端暖区暴雨，帮我分析一下并作出预警",
            None, 10, self._similar_slots(), None, tracker,
        )
        self.assertEqual(response["termination_reason"], "completed")
        self.assertEqual(len(response["matched_cases"]), 1)
        self.assertEqual(response["matched_cases"][0]["case_id"], "c1")
        self.assertEqual(response["forecast_summary"]["main_risk"], "地质灾害滞后")
        # 委派回复使用可读 report 文本。
        self.assertIn("Top 3", response["delegation_replies"][0]["reply"])

class TestRelevanceGate(unittest.TestCase):
    """P3：相关性闸门——无关问题直接联网搜索，不触发 KB/Deep Agent。"""

    def _pg_result(self) -> ResultMessage:
        """构造 PG 预检结果（cases + counts）。"""
        return ResultMessage(
            task_id="pg1", agent_id="pg_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={
                "cases": [_case_dict()],
                "counts": {
                    "total": 6,
                    "case_ids": ["c1"],
                    "groups": [{"key": "暴雨", "count": 3, "dimension": "disaster"}],
                },
            },
            stats={"model_calls": 1, "tool_calls": 1, "elapsed_ms": 10},
        )

    def test_unrelated_routes_to_general_chat(self) -> None:
        """库外问题：route=general_chat、web_search=true、不调用 deep_agent。"""
        deep_agent = MagicMock()
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent)
        response = supervisor.answer("今天重庆天气怎么样")
        self.assertEqual(response["route"], "general_chat")
        self.assertTrue(response["web_search"])
        self.assertIn(
            "general_chat",
            {run["type"] for run in response["agent_runs"]},
        )
        deep_agent.invoke.assert_not_called()

    def test_web_search_failure_fallback(self) -> None:
        """联网失败：返回友好兜底文案，不抛异常。"""
        chat = MagicMock()
        chat.is_available.return_value = True
        chat.answer_general.side_effect = RuntimeError("network down")
        deep_agent = MagicMock()
        supervisor = SupervisorAgent(
            _settings(), MagicMock(), _FakeQa(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), deep_agent=deep_agent, chat=chat,
        )
        response = supervisor.answer("今天重庆天气怎么样")
        self.assertEqual(response["route"], "general_chat")
        self.assertEqual(response["llm_status"], "web_search_failed:RuntimeError")
        self.assertIn("联网搜索暂不可用", response["answer"])

    def test_related_question_not_hijacked_by_gate(self) -> None:
        """领域内问题：闸门不生效，仍进入既有 Deep Agent 管线。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {"messages": [
            AIMessage(content="已完成分析，可参考历史相似个例并给出预警建议。"),
        ]}
        supervisor, _qa = _build_supervisor(deep_agent=deep_agent, pg_result=self._pg_result())
        response = supervisor.answer("晋东南出现极端暖区暴雨，帮我分析一下并作出预警")
        self.assertNotEqual(response["route"], "general_chat")
        self.assertIsNone(response.get("web_search"))
        self.assertEqual(response["termination_reason"], "completed")

    def test_empty_upgrade_appends_web_answer(self) -> None:
        """知识库空结果升级：联网回答追加为独立段落并标记 route。"""
        chat = MagicMock()
        chat.is_available.return_value = True
        chat.answer_general.return_value = "联网补充：这是通用回答。"
        supervisor = SupervisorAgent(
            _settings(), MagicMock(), _FakeQa(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), chat=chat,
        )
        response = {
            "question": "台风是怎么形成的？",
            "answer": "没有检索到足以回答该问题的个例或文本证据。",
            "llm_status": "no_evidence",
            "warnings": [],
            "agent_runs": [],
        }
        slots = {"route": "hybrid"}
        supervisor._upgrade_empty_to_web_search(response, slots)
        self.assertEqual(response["route"], "general_chat_upgraded")
        self.assertTrue(response["web_search"])
        self.assertIn("联网搜索补充", response["answer"])
        self.assertTrue(any("联网搜索补充" in w for w in response["warnings"]))
        self.assertEqual(slots["route"], "general_chat_upgraded")

    def test_finalize_triggers_empty_upgrade(self) -> None:
        """_finalize：no_evidence 且配置开启时自动升级联网。"""
        chat = MagicMock()
        chat.is_available.return_value = True
        chat.answer_general.return_value = "联网补充回答。"
        supervisor = SupervisorAgent(
            _settings(), MagicMock(), _FakeQa(), MagicMock(), MagicMock(), MagicMock(),
            budget=_budget(), chat=chat,
        )
        response = {
            "question": "q",
            "answer": "没有检索到足以回答该问题的个例或文本证据。",
            "llm_status": "no_evidence",
            "warnings": [],
        }
        slots = {"route": "hybrid"}
        result = supervisor._finalize(
            response, slots, BudgetTracker(_budget()), [], "no_evidence"
        )
        self.assertEqual(result["route"], "general_chat_upgraded")
        self.assertIn("联网搜索补充", result["answer"])
        self.assertEqual(result["llm_status"], "called_with_web_search")
