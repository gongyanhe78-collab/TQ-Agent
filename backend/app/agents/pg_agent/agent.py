"""PG 子 Agent：内部 ReAct（≤2 轮）执行结构化检索与反思重写。"""

from __future__ import annotations

import time
from typing import Any, Callable

from app.core.config import Settings
from app.services.query.models import MetricFilter, QueryFilters
from app.agents.protocol import ResultMessage, SubAgentStatus, TaskMessage
from app.agents.tools.schemas import PgCountParams, PgSearchParams
from app.agents.pg_agent.strategies import complete_slots, pick_rewrite_strategy, apply_rewrite


def filters_from_dict(data: dict[str, Any] | None) -> QueryFilters:
    """把 QueryFilters.to_dict() 还原为冻结数据模型。

    参数说明：
        data: 过滤条件字典；为空返回空条件。
    返回：
        QueryFilters 实例。
    """
    if not data:
        return QueryFilters()
    return QueryFilters(
        disasters=tuple(data.get("disasters") or ()),
        regions=tuple(data.get("regions") or ()),
        year=data.get("year"),
        start_date=data.get("start_date"),
        end_date=data.get("end_date"),
        start_month_day=data.get("start_month_day"),
        end_month_day=data.get("end_month_day"),
        primary_disaster_only=bool(data.get("primary_disaster_only")),
        metrics=tuple(
            MetricFilter(
                code=str(item.get("code") or ""),
                min_value=item.get("min_value"),
                max_value=item.get("max_value"),
            )
            for item in (data.get("metrics") or [])
        ),
    )


class PGAgent:
    """PostgreSQL 结构化检索子 Agent（策略型，内部 ReAct ≤2 轮）。

    参数说明：
        settings: 项目配置。
        pg_finder: pg_find_cases 确定性工具；可注入便于测试。
    """

    def __init__(
        self,
        settings: Settings,
        pg_finder: Callable[..., dict[str, Any]] | None = None,
        pg_counter: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.pg_finder = pg_finder or _default_pg_find
        self.pg_counter = pg_counter or _default_pg_count

    def run(self, task: TaskMessage) -> ResultMessage:
        """执行一次 PG 结构化检索任务（最多两轮）。

        参数说明：
            task: A2A 任务消息，context 需含 question 与可选 filters/slots。
        返回：
            ResultMessage；证据不足时 suggested_next=milvus_agent。
        """
        started = time.monotonic()
        question = str(task.context.get("question") or task.instruction)
        filters = filters_from_dict(task.context.get("filters"))
        slots = dict(task.context.get("slots") or {})
        # 计数模式：受约束 COUNT/GROUP BY，返回 total/groups/case_ids + 个例权威事实。
        if task.context.get("count"):
            return self._run_count(task, question, slots, started)
        # 第一轮：先做槽位补全（别名映射 + 地点问句标记）。
        filters, updates = complete_slots(question, filters)
        slots.update(updates)
        try:
            result = self._search(filters)
            status, reflection = self._judge(question, slots, result)
            if status == SubAgentStatus.COMPLETED:
                return self._result(task, result, status, reflection,
                                    started, slots, filters)
            # 第二轮：从策略菜单选一个策略重写后重查。
            strategy = pick_rewrite_strategy(question, filters, result)
            if strategy:
                rewritten = apply_rewrite(strategy, question, filters)
                result2 = self._search(rewritten)
                status2, reflection2 = self._judge(question, slots, result2)
                if status2 == SubAgentStatus.COMPLETED:
                    return self._result(task, result2, status2, reflection2,
                                        started, slots, rewritten)
                reflection = f"{reflection}；重写策略 {strategy} 后仍不足：{reflection2}"
            return self._result(
                task,
                result,
                SubAgentStatus.INSUFFICIENT,
                reflection,
                started,
                slots,
                filters,
                suggested_next="milvus_agent",
            )
        except Exception as exc:
            return ResultMessage(
                task_id=task.task_id,
                agent_id="pg_agent",
                status=SubAgentStatus.FAILED,
                reflection=f"PG 检索失败：{type(exc).__name__}: {exc}",
                warnings=[f"pg_agent 异常：{exc}"],
                stats={"model_calls": 0, "tool_calls": 1,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )

    def _search(self, filters: QueryFilters) -> dict[str, Any]:
        """调用确定性工具执行检索。"""
        params = PgSearchParams(
            disasters=list(filters.disasters),
            regions=list(filters.regions),
            year=filters.year,
            start_date=filters.start_date,
            end_date=filters.end_date,
            metrics=list(filters.metric_codes),
        )
        return self.pg_finder(self.settings, params)

    def _run_count(
        self,
        task: TaskMessage,
        question: str,
        slots: dict[str, Any],
        started: float,
    ) -> ResultMessage:
        """执行一次受约束计数任务：COUNT/GROUP BY + 装载命中的个例事实。

        参数说明：
            task: A2A 任务消息，context 需含 question 与可选 filters/slots。
            question: 用户原始问题。
            slots: 意图槽位（含 count_question/group_by 等）。
            started: 开始时间戳。
        返回：
            ResultMessage；evidence 含 counts 与 cases（计数命中的个例事实）。
        """
        try:
            filters = filters_from_dict(task.context.get("filters"))
            group_by = list(task.context.get("group_by") or [])
            result = self._count(filters, group_by)
            counts = result.get("counts") or {}
            cases = result.get("cases") or []
            reflection = (
                f"PG 计数命中 {counts.get('total', 0)} 个例"
                + (f"，分组 {len(counts.get('groups') or [])} 条" if counts.get("groups") else "")
            )
            return ResultMessage(
                task_id=task.task_id,
                agent_id="pg_agent",
                status=SubAgentStatus.COMPLETED if counts.get("total", 0) > 0
                else SubAgentStatus.INSUFFICIENT,
                evidence={"counts": counts, "cases": cases, "slots": slots},
                reflection=reflection,
                suggested_next="milvus_agent" if counts.get("total", 0) > 0 else "",
                warnings=[],
                stats={"model_calls": 0, "tool_calls": 2 if cases else 1,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )
        except Exception as exc:
            return ResultMessage(
                task_id=task.task_id,
                agent_id="pg_agent",
                status=SubAgentStatus.FAILED,
                reflection=f"PG 计数失败：{type(exc).__name__}: {exc}",
                warnings=[f"pg_agent 计数异常：{exc}"],
                stats={"model_calls": 0, "tool_calls": 1,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )

    def _count(
        self, filters: QueryFilters, group_by: list[str]
    ) -> dict[str, Any]:
        """构造计数参数并调用确定性计数工具，命中时装载个例事实。

        参数说明：
            filters: 结构化过滤条件。
            group_by: 受约束分组维度列表（disaster/month/region/year）。
        """
        params = PgCountParams(
            disasters=list(filters.disasters),
            regions=list(filters.regions),
            year=filters.year,
            start_date=filters.start_date,
            end_date=filters.end_date,
            metrics=list(filters.metric_codes),
            group_by=group_by,
        )
        counts = self.pg_counter(self.settings, params)
        case_ids = list(counts.get("case_ids") or [])
        cases: list[dict[str, Any]] = []
        if case_ids:
            cases = _default_load_cases(self.settings, case_ids)
        return {"counts": counts, "cases": cases}

    def _judge(
        self,
        question: str,
        slots: dict[str, Any],
        result: dict[str, Any],
    ) -> tuple[SubAgentStatus, str]:
        """判定结构化证据是否足以回答子任务。

        参数说明：
            question: 用户原始问题（保留备用）。
            slots: 补全后的槽位。
            result: 检索结果字典。
        """
        cases = result.get("cases") or []
        if not cases:
            return SubAgentStatus.INSUFFICIENT, "PG 结构化条件未命中任何个例"
        has_location = any(
            metric.get("location") for case in cases
            for metric in (case.get("metrics") or [])
        )
        metric_codes = slots.get("metric_codes") or []
        if metric_codes:
            covered = {
                metric.get("code") for case in cases
                for metric in (case.get("metrics") or [])
            }
            if not all(code in covered for code in metric_codes):
                return (
                    SubAgentStatus.INSUFFICIENT,
                    f"结构化指标未覆盖 {metric_codes}，缺少数值/地点细节",
                )
        if slots.get("location_question") and not has_location:
            return (
                SubAgentStatus.INSUFFICIENT,
                "问题含地点问句，但结构化指标缺少 location，需要原文站点细节",
            )
        return SubAgentStatus.COMPLETED, "结构化证据已覆盖问题关键槽位"

    def _result(
        self,
        task: TaskMessage,
        result: dict[str, Any],
        status: SubAgentStatus,
        reflection: str,
        started: float,
        slots: dict[str, Any],
        filters: QueryFilters,
        suggested_next: str = "",
    ) -> ResultMessage:
        """构造 A2A 结果消息。"""
        return ResultMessage(
            task_id=task.task_id,
            agent_id="pg_agent",
            status=status,
            evidence={"cases": result.get("cases") or [], "slots": slots},
            reflection=reflection,
            suggested_next=suggested_next,
            warnings=[],
            stats={
                "model_calls": 0,
                "tool_calls": 2 if "strategy" in reflection else 1,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            },
        )


def _default_pg_find(settings: Settings, params: PgSearchParams) -> dict[str, Any]:
    """默认 pg_find_cases 实现，延迟导入避免循环依赖。"""
    from app.agents.tools.pg_tools import pg_find_cases
    return pg_find_cases(settings, params)


def _default_pg_count(settings: Settings, params: PgCountParams) -> dict[str, Any]:
    """默认 pg_count_cases 实现，延迟导入避免循环依赖。"""
    from app.agents.tools.pg_tools import pg_count_cases
    return pg_count_cases(settings, params)


def _default_load_cases(settings: Settings, case_ids: list[str]) -> list[dict[str, Any]]:
    """按个例白名单装载权威事实，延迟导入避免循环依赖。"""
    from app.storage.postgres.query_repository import load_cases_by_ids
    return load_cases_by_ids(settings, case_ids)
