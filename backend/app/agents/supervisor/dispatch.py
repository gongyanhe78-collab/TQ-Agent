"""Supervisor 子 Agent 派发与槽位转换。"""

from __future__ import annotations

import uuid
from typing import Any

from datetime import date
from typing import Any

from app.agents.protocol import ResultMessage, TaskMessage
from app.services.query.models import MetricFilter, QueryFilters
from app.agents.supervisor.state import AgentState
from app.services.query.models import RetrievalResult


def dispatch_pg(
    question: str,
    slots: dict[str, Any],
    fast: RetrievalResult | None,
    tracker: Any,
    pg_agent: Any,
) -> ResultMessage:
    """构造并派发 PG 子 Agent 任务。

    参数说明：
        question: 用户问题。
        slots: 意图槽位。
        fast: 快速路径检索结果（用于继承过滤条件）。
        tracker: 预算计数器。
        pg_agent: PG 子 Agent 实例。
    """
    count_mode = bool(slots.get("count_question"))
    filters = _count_filters(slots) if count_mode else (
        fast.filters if fast is not None else None
    )
    task = TaskMessage(
        task_id=uuid.uuid4().hex[:8],
        agent_id="pg_agent",
        instruction=question,
        context={
            "question": question,
            "filters": _filters_to_payload(filters),
            "slots": slots,
            "count": count_mode,
            "group_by": list(slots.get("group_by") or []) if count_mode else [],
        },
        budget={"model_calls": 2},
    )
    tracker.count_tool_call()
    return pg_agent.run(task)


def dispatch_milvus(
    question: str,
    slots: dict[str, Any],
    case_ids: list[str] | None,
    top_k: int,
    tracker: Any,
    milvus_agent: Any,
) -> ResultMessage:
    """构造并派发 Milvus 子 Agent 任务（带 PG 白名单）。

    参数说明：
        question: 用户问题。
        slots: 意图槽位（保留备用）。
        case_ids: PG 已定位的个例白名单；None 表示全库检索。
        top_k: 文本候选数。
        tracker: 预算计数器。
        milvus_agent: Milvus 子 Agent 实例。
    """
    task = TaskMessage(
        task_id=uuid.uuid4().hex[:8],
        agent_id="milvus_agent",
        instruction=question,
        context={"question": question, "case_ids": case_ids, "top_k": top_k},
        budget={"model_calls": 1},
    )
    tracker.count_tool_call()
    return milvus_agent.run(task)


def dispatch_object(state: AgentState, tracker: Any, object_agent: Any) -> ResultMessage:
    """构造并派发 Object 子 Agent 任务。

    参数说明：
        state: 当前证据包。
        tracker: 预算计数器。
        object_agent: Object 子 Agent 实例。
    """
    task = TaskMessage(
        task_id=uuid.uuid4().hex[:8],
        agent_id="object_agent",
        instruction="装配图件证据",
        context={
            "case_ids": [case.case_id for case in state.cases],
            "disasters": state.slots.get("disasters") or [],
            "max_images": 8,
        },
    )
    tracker.count_tool_call()
    return object_agent.run(task)


def slots_from_intent(intent: Any) -> dict[str, Any]:
    """把 QueryIntent 转换为槽位字典（含比较/多目标槽位）。"""
    comparison = intent.comparison_filters
    return {
        "disasters": list(intent.filters.disasters),
        "regions": list(intent.filters.regions),
        "year": intent.filters.year,
        "start_date": intent.filters.start_date.isoformat() if intent.filters.start_date else None,
        "end_date": intent.filters.end_date.isoformat() if intent.filters.end_date else None,
        "start_month_day": intent.filters.start_month_day,
        "end_month_day": intent.filters.end_month_day,
        "metric_codes": list(intent.metric_codes),
        "location_question": bool(intent.location_question),
        "location_level": intent.location_level or "",
        "count_question": bool(intent.count_question),
        "group_by": list(intent.group_by),
        "route": intent.route,
        "multi_target": bool(intent.multi_target),
        "comparison_start_date": comparison.start_date.isoformat() if comparison and comparison.start_date else None,
        "comparison_end_date": comparison.end_date.isoformat() if comparison and comparison.end_date else None,
        "comparison_start_month_day": comparison.start_month_day if comparison else None,
        "comparison_end_month_day": comparison.end_month_day if comparison else None,
        "cross_turn_ref": bool(intent.cross_turn_ref),
        "memory_case_refs": list(intent.memory_case_refs),
    }

def _filters_to_payload(
    filters: QueryFilters | dict[str, Any] | None,
) -> dict[str, Any] | None:
    """把 QueryFilters 或 dict 统一转为 pg_agent 期望的 dict 载荷。

    参数说明：
        filters: QueryFilters 或 QueryFilters.to_dict() 产物（dict），或 None。
    返回：
        dict 形态的过滤条件；None 原样返回。
    """
    if filters is None:
        return None
    if isinstance(filters, QueryFilters):
        return filters.to_dict()
    return dict(filters)


def _count_filters(slots: dict[str, Any]) -> QueryFilters:
    """从意图槽位重建计数用结构化条件（含月日窗，避免快速路径被跳过时空条件）。

    参数说明：
        slots: 意图槽位（disasters/regions/year/dates/month_day/metrics）。
    返回：
        QueryFilters；未识别的维度保持为空。
    """
    return QueryFilters(
        disasters=tuple(slots.get("disasters") or ()),
        regions=tuple(slots.get("regions") or ()),
        year=slots.get("year"),
        start_date=_parse_iso(slots.get("start_date")),
        end_date=_parse_iso(slots.get("end_date")),
        start_month_day=slots.get("start_month_day"),
        end_month_day=slots.get("end_month_day"),
        metrics=tuple(
            MetricFilter(code=code)
            for code in (slots.get("metric_codes") or ())
        ),
    )


def _parse_iso(value: Any) -> date | None:
    """把 ISO 日期字符串解析为 date；空值或非法值返回 None。"""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None
