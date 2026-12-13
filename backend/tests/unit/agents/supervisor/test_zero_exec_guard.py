"""方案 B：Deep Agent 图内零执行/未完成语态兜底单元测试。

覆盖：
1. _final_answer_is_unfinished 纯函数判定；
2. 图内零执行（无 write_todos/无委派/无工具产出）时，模型"我需要…"计划文本
   不得透传，强制走证据约束合成（qa.synthesize）；
3. 图内有计划但最终回答仍以未完成语态开头时，同样回退证据约束合成。
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import json

from langchain_core.messages import AIMessage, ToolMessage

from app.agents.supervisor import AgentBudget, BudgetTracker, SupervisorAgent
from app.agents.supervisor.agent import _final_answer_is_unfinished
from app.agents.protocol import ResultMessage, SubAgentStatus
from app.core.config import Settings
from app.services.query.models import QueryFilters, RetrievalResult


def _settings() -> Settings:
    """构造测试配置。"""
    return Settings.from_env()


def _budget() -> AgentBudget:
    """构造宽松预算，避免测试中途触发预算终止。"""
    return AgentBudget(max_seconds=60, max_steps=8, max_model_calls=20)


def _case_dict(case_id: str = "c1", title: str = "7月28日强对流天气过程") -> dict:
    """构造 PG 返回的个例字典（含 warnings 字段）。"""
    return {
        "case_id": case_id,
        "case_code": "2025-07-28",
        "title": title,
        "start_date": "2025-07-28",
        "end_date": "2025-07-28",
        "disasters": ["强对流"],
        "regions": ["山西"],
        "metrics": [],
        "warnings": [
            {
                "warning_id": "w1",
                "issue_time": "2025-07-28T17:33:00",
                "warning_type": "雷暴大风",
                "level": "蓝色",
                "area_text": "山西",
                "content": "雷暴大风蓝色预警",
                "phase": "during",
            }
        ],
    }


class _FakeQa:
    """模拟 QuestionAnswerAgent：记录合成路径，便于断言走证据约束合成。"""

    def __init__(self) -> None:
        self.last_result = None
        self.synthesized = False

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
        """证据约束合成：确定性路径，不采用模型 final_answer。"""
        self.last_result = result
        self.synthesized = True
        return self._response(result, "确定性合成答案（含预警依据）", False, "ok")

    def synthesize_with_answer(self, result: RetrievalResult, answer: str) -> dict:
        """采用模型 final_answer 的路径。"""
        self.last_result = result
        return self._response(result, answer, True, "ok")

    def answer(self, question: str, filters=None, top_k: int = 10) -> dict:
        """降级回答路径。"""
        return self._response(
            RetrievalResult(question=question, route="degraded", filters={}),
            "降级回答", False, "ok",
        )


def _build_supervisor(deep_agent=None, pg_result=None):
    """构造 Supervisor 及 mock 依赖（pg 预检产出带预警的 case）。"""
    settings = _settings()
    retrieval = MagicMock()
    retrieval.retrieve.return_value = RetrievalResult(
        question="q", route="agent_loop",
        filters=QueryFilters().to_dict(),
        warnings=[],
    )
    qa = _FakeQa()
    pg_agent = MagicMock()
    if pg_result is not None:
        pg_agent.run.return_value = pg_result
    milvus_agent = MagicMock()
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


def _pg_result() -> ResultMessage:
    """构造 PG 预检结果：prepass 已确定性检索到 1 个 case（含预警）。"""
    return ResultMessage(
        task_id="pg1", agent_id="pg_agent",
        status=SubAgentStatus.COMPLETED,
        evidence={"cases": [_case_dict()]},
        stats={"model_calls": 0, "tool_calls": 1, "elapsed_ms": 10},
    )


def _cross_turn_slots() -> dict:
    """构造跨轮指代槽位（"这次灾害"指上一轮个例），触发 deep 编排。"""
    return {
        "count_question": False, "group_by": [],
        "disasters": [], "regions": [],
        "year": None, "start_date": None, "end_date": None,
        "start_month_day": None, "end_month_day": None,
        "metric_codes": [], "location_question": False, "location_level": "",
        "route": "agent_loop",
        "cross_turn_ref": True,
        "memory_case_refs": [
            {"case_id": "c1", "title": "7月28日强对流天气过程"},
        ],
    }


class FinalAnswerUnfinishedTest(unittest.TestCase):
    """_final_answer_is_unfinished 纯函数判定。"""

    def test_unfinished_openings(self) -> None:
        """以计划/思考措辞开头的回答应判为未完成。"""
        for text in (
            "我需要：1. 先定位白名单内的个例 2. 检索预警信息 3. 分析预警是否准确",
            "首先，我应该先检索一下数据库",
            "接下来我要调用 pg_find_cases",
            "  我需要先分析一下用户意图",  # 前导空格也应识别
            "我的计划是先统计再对比",
        ):
            with self.subTest(text=text[:20]):
                self.assertTrue(_final_answer_is_unfinished(text))

    def test_completed_answers(self) -> None:
        """正常结论正文不应判为未完成。"""
        for text in (
            "7月28日强对流天气过程灾前发布暴雨蓝色预警 5 条，预警基本准确。",
            "共发生 3 次灾害过程。",
            "",
            "分析完成。",
        ):
            with self.subTest(text=text[:20]):
                self.assertFalse(_final_answer_is_unfinished(text))


class ZeroExecGuardTest(unittest.TestCase):
    """方案 B：图内零执行/未完成语态兜底。"""

    def test_zero_exec_plan_text_falls_back_to_synthesize(self) -> None:
        """模型只输出"我需要…"计划文本、未调用任何工具时，不得透传页面，
        必须走证据约束合成（用 prepass 已检索的 case 生成真实答案）。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {
            "messages": [
                AIMessage(
                    content=(
                        "用户在问\"这次灾害前有没有预警信息，预警是否准确\"。\n\n"
                        "我需要：\n1. 先定位白名单内的个例（特别是7月28日强对流天气过程）\n"
                        "2. 检索该个例的预警信息\n3. 分析预警是否准确"
                    ),
                ),
            ]
        }
        supervisor, qa = _build_supervisor(
            deep_agent=deep_agent, pg_result=_pg_result(),
        )
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "这次灾害前有没有预警信息，预警是否准确",
            None, 10, _cross_turn_slots(), None, tracker,
        )

        # 必须走证据约束合成，而不是透传计划文本。
        self.assertTrue(qa.synthesized)
        self.assertEqual(response["answer"], "确定性合成答案（含预警依据）")
        self.assertNotIn("我需要", response["answer"])
        # warning 明确提示用户已改用证据约束合成。
        self.assertTrue(
            any("已改用证据约束合成" in w for w in response["warnings"]),
            f"warnings 应含改用合成的提示，实际: {response['warnings']}",
        )
        # 合成仍基于 prepass 的权威 case（含预警）。
        self.assertEqual(len(response["cases"]), 1)
        self.assertEqual(response["cases"][0]["case_id"], "c1")

    def test_unfinished_opening_with_plan_still_falls_back(self) -> None:
        """图内有 write_todos 计划，但最终回答仍以"我需要"开头时，
        未完成语态拦截应回退证据约束合成（与零执行检测双保险）。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "write_todos",
                        "args": {"todos": [{"status": "in_progress", "content": "加载预警"}]},
                        "id": "t1",
                    }],
                ),
                AIMessage(content="我需要：先加载预警信息再分析准确性"),
            ]
        }
        supervisor, qa = _build_supervisor(
            deep_agent=deep_agent, pg_result=_pg_result(),
        )
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "这次灾害前有没有预警信息，预警是否准确",
            None, 10, _cross_turn_slots(), None, tracker,
        )

        self.assertTrue(qa.synthesized)
        self.assertEqual(response["answer"], "确定性合成答案（含预警依据）")
        self.assertNotIn("我需要", response["answer"])
        self.assertTrue(
            any("已改用证据约束合成" in w for w in response["warnings"]),
            f"warnings 应含改用合成的提示，实际: {response['warnings']}",
        )

    def test_normal_final_answer_is_kept(self) -> None:
        """图内正常执行并给出完整结论时，final_answer 应保留（不误伤）。"""
        deep_agent = MagicMock()
        deep_agent.invoke.return_value = {
            "messages": [
                # 图内确有执行：write_todos 计划 + task 委派 + 工具证据产出
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "write_todos",
                        "args": {"todos": [{"status": "in_progress", "content": "加载7月28日强对流预警"}]},
                        "id": "p",
                    }],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "task",
                        "args": {"subagent_type": "pg_agent", "description": "加载7月28日强对流天气过程预警"},
                        "id": "t",
                    }],
                ),
                ToolMessage(
                    content=json.dumps({"cases": [_case_dict()]}, ensure_ascii=False),
                    tool_call_id="t",
                ),
                AIMessage(content="7月28日强对流天气过程灾前发布暴雨蓝色预警 5 条，预警基本准确。"),
            ]
        }
        supervisor, _qa = _build_supervisor(
            deep_agent=deep_agent, pg_result=_pg_result(),
        )
        tracker = BudgetTracker(_budget())

        response = supervisor._run_deep_agent(
            "这次灾害前有没有预警信息，预警是否准确",
            None, 10, _cross_turn_slots(), None, tracker,
        )

        # 完整结论直接透传，不触发合成回退。
        self.assertIn("暴雨蓝色预警", response["answer"])


if __name__ == "__main__":
    unittest.main()
