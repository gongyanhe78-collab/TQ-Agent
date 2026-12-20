"""Supervisor Deep Agents 任务提示词与触发判定。"""

from __future__ import annotations

from typing import Any

from app.agents.supervisor.state import AgentState
from app.services.query.qa_evidence import MAX_CASES_IN_CONTEXT


# --------------------------------------------------------------------------
# Deep Agents 生产路径辅助函数
# --------------------------------------------------------------------------

_DEEP_AGENT_TERMS = (
    "实况", "详情", "具体", "怎么个", "为什么", "原因", "对比", "比较",
    "差异", "分析", "总结", "不同", "差别", "区别", "不同点",
)


def _needs_deep_agent(slots: dict[str, Any], question: str) -> bool:
    """判断问题是否需要 Deep Agent 深度编排（plan + 子 Agent 委派）。

    参数说明：
        slots: 意图槽位。
        question: 用户原始问题。
    返回：
        含地点问句或需要多步推理/详情时返回 True；纯结构化计数返回 False。
    """
    # 相似个例匹配类问题必须走 Deep 编排，由主 Agent 委派 smart_case_match_agent。
    if slots.get("route") == "similar_cases":
        return True
    if slots.get("location_question"):
        return True
    # 比较/多目标问题必须拆多个子任务（1月计数、7月计数、比较），强制深度编排。
    if slots.get("multi_target"):
        return True
    # 跨轮指代（用户指代上一轮已定位个例）必须走 Deep 编排，
    # 确保 _compose_deep_task 注入记忆白名单并形成硬约束。
    if slots.get("cross_turn_ref"):
        return True
    return any(term in question for term in _DEEP_AGENT_TERMS)


def _compose_comparison_hint(slots: dict[str, Any]) -> str:
    """生成比较/多目标任务的第二目标提示文本。

    参数说明：
        slots: 意图槽位（含 multi_target 与 comparison_* 字段）。
    返回：
        提示文本；非多目标问题返回空串。
    """
    if not slots.get("multi_target"):
        return ""
    start = slots.get("comparison_start_date")
    end = slots.get("comparison_end_date")
    start_md = slots.get("comparison_start_month_day")
    end_md = slots.get("comparison_end_month_day")
    if start and end:
        window = f"{start} ~ {end}"
    elif start_md and end_md:
        window = (
            f"{start_md // 100}月{start_md % 100}日 ~ "
            f"{end_md // 100}月{end_md % 100}日"
        )
    else:
        window = "未明确（请结合问题自行拆解目标时间窗）"
    return (
        "这是一个多目标比较问题，必须拆成多个子任务分别统计/检索后再对比。"
        f"另一个目标时间窗：{window}。"
        "请先用 write_todos 规划子任务（如 1月计数、7月计数、比较），"
        "再按需委派 pg_agent/milvus_agent。"
    )


def _compose_similar_case_hint(slots: dict[str, Any]) -> str:
    """相似个例类任务：明确要求主 Agent 委派 smart_case_match_agent。

    参数说明：
        slots: 意图槽位（含 route）。
    返回：
        委派提示文本；非相似个例路由返回空串。
    """
    if slots.get("route") != "similar_cases":
        return ""
    memory_refs = slots.get("memory_case_refs") or []
    memory_kb_hit = [
        ref for ref in memory_refs
        if (ref.get("reference_type") or "") == "knowledge_case"
    ]
    # P3（2026-11-23 修复）：若上一轮已定位库内个例（knowledge_case 白名单）
    # 或存在跨轮指代，说明描述的是库内已有过程，禁止委派 smart_case_match_agent，
    # 避免与 _SUBAGENT_TRIGGER_GUIDE 的“命中库内就不调用”约束互相冲突。
    if memory_kb_hit or slots.get("cross_turn_ref"):
        return (
            "用户指代的是上一轮已定位的库内个例：直接做库内分析，"
            "禁止委派 smart_case_match_agent，禁止按日期窗/灾种重新全库检索。"
        )
    return (
        "这是一个相似个例匹配任务：请用 write_todos 规划后，"
        "委派 smart_case_match_agent 去历史个例库匹配相似过程并做参考分析，"
        "不要用 pg_find_cases 自行罗列个例。"
    )


_SUBAGENT_TRIGGER_GUIDE = (
    "【子 Agent 触发场景】\n"
    "- smart_case_match_agent：仅当知识库预检未命中、且上一轮记忆也未定位库内个例——"
    "用户描述的是【不在库中的当前/新发生灾害过程】（实况/环流/强度描述，问题无具体库内日期锚点）"
    "并要求分析、预警、预报、预判或历史参考时，才委派 smart_case_match_agent "
    "去历史个例库匹配 top3 相似个例做参考研判；若预检已命中库内个例，或上一轮记忆"
    "已定位库内个例（如“分析一下7月28日强对流天气过程”这类库内已有过程，或“帮我分析一下"
    "1月3号这个灾害”指代上一轮列出的库内过程），直接做库内分析，"
    "不要调用 smart_case_match_agent，也不要用 milvus_search_chunks / pg_find_cases "
    "自行罗列替代。\n"
    "- pg_agent / milvus_agent / object_agent：结构化检索、原文检索、图件装配。"
)


def _compose_deep_task(question: str, state: AgentState) -> str:
    """组装 Deep Agents 委派任务：问题 + 确定性预检摘要 + 个例白名单。

    参数说明：
        question: 用户原始问题。
        state: 预检后的证据包（counts/cases 已由 PG 确定性填充）。
    返回：
        交给主 Agent 的完整任务文本。
    """
    lines = [f"用户问题：{question}", ""]
    hint = _compose_comparison_hint(state.slots)
    if hint:
        lines.append(hint)
        lines.append("")
    similar_hint = _compose_similar_case_hint(state.slots)
    if similar_hint:
        lines.append(similar_hint)
        lines.append("")
    if state.counts:
        lines.append(f"确定性预检：共命中 {state.counts.total} 个灾害个例。")
        if state.counts.groups:
            group_text = "；".join(
                f"{item.key} {item.count}次" for item in state.counts.groups[:10]
            )
            lines.append(f"分组统计：{group_text}")
    # 跨轮指代：用户指代上一轮已定位个例，以记忆白名单为唯一事实来源，
    # 不再输出 prepass 宽泛的「已定位个例」列表，避免两个白名单冲突（如 2.19 被误带入）。
    cross_turn = bool(state.slots.get("cross_turn_ref"))
    memory_refs = state.slots.get("memory_case_refs") or []
    if cross_turn and memory_refs:
        lines.append("【上一轮指代个例（强制白名单）】")
        for ref in memory_refs[:40]:
            title = ref.get("title") or ref.get("case_id") or ""
            lines.append(f"- {title}")
        whitelist_ids = ",".join(
            ref.get("case_id") or "" for ref in memory_refs[:40]
        )
        lines.append(f"强制白名单 case_ids：{whitelist_ids}")
        lines.append(
            "用户指代的是上一轮已定位的个例。只允许分析白名单内个例；"
            "禁止按日期窗/灾种重新全库检索，禁止扩大到白名单之外；"
            "委派 milvus_agent/object_agent 时 case_ids 必须等于该白名单。"
        )
    else:
        if state.cases:
            lines.append("已定位个例：")
            for case in state.cases[:MAX_CASES_IN_CONTEXT]:
                date_range = (
                    f"（{case.start_date}~{case.end_date or ''}）"
                    if case.start_date else ""
                )
                lines.append(f"- {case.title}{date_range}")
            hidden = len(state.cases) - min(len(state.cases), MAX_CASES_IN_CONTEXT)
            if hidden > 0:
                lines.append(
                    f"（另有 {hidden} 个未列出，共 {len(state.cases)} 个；"
                    "需要时按下方白名单 case_ids 取详情）"
                )
        case_ids = [case.case_id for case in state.cases[:50]]
        if not case_ids and state.counts:
            case_ids = list(state.counts.case_ids[:50])
        if case_ids:
            lines.append(f"个例白名单 case_ids：{','.join(case_ids)}")
            lines.append("需要原文站点级细节时，请把上述 case_ids 白名单传给 milvus_search_chunks。")
    # P3：注入会话短期记忆（上一轮问答 + 可用个例），支持「这8次」类跨轮指代。
    memory_packet = state.slots.get("memory_packet") or {}
    previous_turn = memory_packet.get("previous_turn") or {}
    available_refs = memory_packet.get("available_case_refs") or []
    if previous_turn or available_refs:
        lines.append("")
        lines.append("【历史上下文（上一轮会话记忆）】")
        if previous_turn.get("question"):
            lines.append(f"上一轮问题：{previous_turn.get('question')}")
        if previous_turn.get("answer_summary"):
            lines.append(f"上一轮结论：{previous_turn.get('answer_summary')}")
        if available_refs:
            lines.append("上一轮已定位个例：")
            for ref in available_refs[:20]:
                title = ref.get("title") or ref.get("case_id") or ""
                date_range = ref.get("date_range") or ""
                lines.append(f"- {title}{'（' + date_range + '）' if date_range else ''}")
            case_ids = ",".join(ref.get("case_id") or "" for ref in available_refs[:40])
            lines.append(f"个例白名单 case_ids：{case_ids}")
            lines.append(
                "若用户指代这些个例（如「这8次/上述个例」），"
                "请直接复用上述 case_ids 取详情，不要重新全库检索。"
            )
        lines.append("")
    # P4：注入长期记忆画像（用户偏好/关注区域/分析习惯）。
    profile_text = str((memory_packet.get("profile_text") or "")).strip()
    if profile_text:
        lines.append("")
        lines.append("【用户画像与长期偏好】")
        lines.append(profile_text)
        lines.append("")
    # P5：注入会话级临时反馈要求（低权限，仅影响回答质量，不改变检索范围）。
    guidance_text = str((memory_packet.get("guidance_text") or "")).strip()
    if guidance_text:
        lines.append("")
        lines.append("【会话反馈要求】")
        lines.append(guidance_text)
        lines.append("")
    # P3：重新生成的附加指令单独成段（低权限，仅影响本次回答质量）。
    regeneration_instruction = str(
        (memory_packet.get("regeneration_instruction") or "")).strip()
    if regeneration_instruction:
        lines.append("")
        lines.append("【本次重新生成要求】")
        lines.append(regeneration_instruction)
        lines.append("")
    # M1：无论 route 是否 similar_cases，都注入子 Agent 触发场景说明，
    # 把"是否需要相似个例参考"的判断权交给主 Agent（不依赖硬编码关键词）。
    lines.append("")
    lines.append(_SUBAGENT_TRIGGER_GUIDE)
    lines.append("")
    lines.append("请继续完成回答：先判断用户意图属于哪类，再用 write_todos 规划并委派，最终给出完整结论。")
    return "\n".join(lines)
