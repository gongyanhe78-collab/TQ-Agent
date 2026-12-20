"""Supervisor Deep/开放域证据与最终答案抽取工具。"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage


# 委派回复文本上限：超长按段落中间截断（保留头尾）。
# 说明：早期实现只保留开头，会把长回复尾部（如 7 月第 6 次过程的 46.8℃）丢掉，
#      导致模型引用该数值时证据校验失败；改为保留头尾后，两端关键数值均保留。
_DELEGATE_REPLY_MAX_CHARS = 6000


def _delegate_reply_title(agent: str, task: str) -> str:
    """构造委派回复证据块标题，尽量带上目标月份便于区分。"""
    match = re.search(r"(20\d{2})?\s*年?(\d{1,2})月", task or "")
    if match:
        year = match.group(1) or ""
        month = match.group(2)
        if year:
            return f"子Agent回复：{agent}（{year}年{month}月）"
        return f"子Agent回复：{agent}（{month}月）"
    return f"子Agent回复：{agent}"


def _clip_delegate_reply(reply: str, max_chars: int = _DELEGATE_REPLY_MAX_CHARS) -> str:
    """超长委派回复中间截断，保留开头统计与尾部极端数值；普通长度原样保留。"""
    if len(reply) <= max_chars:
        return reply
    head_budget = max_chars * 2 // 3
    tail_budget = max_chars - head_budget
    head = reply[:head_budget]
    tail = reply[-tail_budget:]
    # 尽量在段落边界截断，避免切断句子。
    head_cut = head.rfind("\n\n")
    if head_cut > 0:
        head = head[:head_cut]
    tail_cut = tail.find("\n\n")
    if tail_cut != -1:
        tail = tail[tail_cut + 2:]
    return head.rstrip() + "\n……（委派回复中间部分已截断）……\n" + tail.lstrip()


def _extract_deep_evidence(
    graph_result: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """从 Deep Agents 图输出消息提取计划、委派记录、委派回复与结构化证据。

    参数说明：
        graph_result: graph.invoke() 返回的 {"messages": [...]}。
    返回：
        (plan_steps, delegation_runs, evidence)：
        plan_steps: write_todos 计划调用记录；
        delegation_runs: task 子 Agent 委派记录；
        evidence: {"cases"/"chunks"/"images"/"counts"/"delegation_replies"} 结构化证据。
    """
    plan_steps: list[dict[str, Any]] = []
    delegation_runs: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {
        "cases": [], "chunks": [], "images": [], "counts": None,
        "delegation_replies": [],
        "matched_cases": [], "forecast_summary": {}, "forecast_tips": [],
    }
    # task 工具调用 id -> {"agent", "task"}，用于把 ToolMessage 关联到委派调用。
    task_calls: dict[str, dict[str, Any]] = {}
    delegate_seq = 0
    for message in graph_result.get("messages") or []:
        for tool_call in (getattr(message, "tool_calls", None) or []):
            name = str(tool_call.get("name") or "")
            args = tool_call.get("args") or {}
            if name == "write_todos":
                plan_steps.append({
                    "type": "plan", "tool": "write_todos", "todos": args,
                })
            elif name in (
                "pg_find_cases", "pg_count_cases", "milvus_search_chunks",
                "object_lookup_images", "smart_case_match_search",
            ):
                # M6：记录主 Agent 直接工具调用（供前端"Agent 执行流程"面板展示）。
                delegation_runs.append({
                    "type": "tool", "tool": name,
                    "args": _summarize_run_args(dict(args)),
                    "agent": "supervisor",
                })
            elif name == "task":
                agent = str(args.get("subagent_type") or args.get("agent") or "")
                task = str(args.get("description") or args.get("task") or "")
                delegation_runs.append({
                    "type": "delegate", "tool": "task",
                    "agent": agent,
                    "task": task,
                })
                call_id = tool_call.get("id")
                if call_id:
                    task_calls[str(call_id)] = {"agent": agent, "task": task}
        # 委派回复识别：deepagents 的 TaskMessage 内容是子 Agent 最后一条文本回复，
        # 而非内部工具 JSON；把它并入证据集（方案 A），让校验与合成可见委派产出。
        task_info = None
        call_id = getattr(message, "tool_call_id", None)
        if call_id:
            task_info = task_calls.get(str(call_id))
        if isinstance(message, ToolMessage) and task_info:
            reply = str(getattr(message, "content", "") or "").strip()
            task = task_info["task"]
            # 结构化回复（response_format）时，ToolMessage 内容是 JSON；
            # 用其中的 report 字段作为可读回复展示，结构化字段走下方证据提取。
            payload = _parse_tool_json(reply)
            display_reply = reply
            if isinstance(payload, dict) and payload.get("report"):
                display_reply = str(payload["report"])
            # 防回声：回复文本 == 委派任务文本视为未回复，不回流证据。
            if reply and reply != task.strip():
                evidence["delegation_replies"].append({
                    "agent": task_info["agent"],
                    "task": task,
                    "reply": display_reply,
                })
                # 纯文本回复并入 chunks（chunk_type=delegate_reply）；
                # JSON 证据仍走既有结构化路径，避免重复计一次。
                if _parse_tool_json(reply) is None:
                    delegate_seq += 1
                    evidence["chunks"].append({
                        "chunk_id": f"delegate:{task_info['agent']}:{delegate_seq}",
                        "case_id": "",
                        "case_code": "",
                        "chunk_type": "delegate_reply",
                        "title": _delegate_reply_title(task_info["agent"], task),
                        "text": _clip_delegate_reply(reply),
                        "score": 1.0,
                        "seq": 0,
                    })
        payload = _parse_tool_json(getattr(message, "content", ""))
        if not payload:
            continue
        if payload.get("cases"):
            evidence["cases"].extend(payload["cases"])
        if payload.get("chunks"):
            evidence["chunks"].extend(payload["chunks"])
        if payload.get("images"):
            evidence["images"].extend(payload["images"])
        if payload.get("matched_cases"):
            evidence["matched_cases"].extend(payload["matched_cases"])
        if payload.get("forecast_summary"):
            evidence["forecast_summary"] = payload["forecast_summary"]
        if payload.get("forecast_tips"):
            evidence["forecast_tips"].extend(payload["forecast_tips"])
        if "total" in payload or "groups" in payload:
            evidence["counts"] = payload
    return plan_steps, delegation_runs, evidence


def _summarize_run_args(args: dict[str, Any]) -> dict[str, Any]:
    """工具调用参数摘要：长浮点向量只保留长度，其余 JSON 安全化。

    参数说明：
        args: 工具调用参数 dict。
    返回：
        可 JSON 序列化的参数摘要。
    """
    summary: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, list):
            if value and all(isinstance(item, (int, float)) for item in value) and len(value) > 8:
                summary[key] = f"list[{len(value)}]"
            else:
                summary[key] = list(value)
        elif isinstance(value, dict):
            summary[key] = _summarize_run_args(value)
        elif value is not None:
            summary[key] = value
    return summary


def _parse_tool_json(content: Any) -> dict[str, Any] | None:
    """把工具结果消息内容解析为 JSON 字典；非 JSON 内容返回 None。

    参数说明：
        content: langchain 消息内容（工具结果通常为 JSON 字符串）。
    返回：
        解析后的字典；无法解析或不是字典时返回 None。
    """
    if not isinstance(content, str) or not content.strip():
        return None
    text = content.lstrip()
    if not (text.startswith("{") or text.startswith("[")):
        return None
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _final_answer_is_unfinished(answer: str) -> bool:
    """判断主 Agent 最终回答是否处于"未完成语态"（以计划/思考措辞开头）。

    参数说明：
        answer: 主 Agent 最终回答文本。
    返回：
        True 表示回答以"我需要/首先/接下来/我的计划是"等未完成措辞开头，
        说明模型把推理草稿当成了最终答案，应回退证据约束合成。
    """
    text = answer.strip()
    return bool(
        re.match(
            r"^(我需要|首先|接下来|我的计划是|先让我|让我先|我在想)",
            text,
        )
    )


def _final_answer_too_weak(answer: str, result: Any) -> bool:
    """判断主 Agent 最后一条回答是否"过弱"（短且无任何证据引用/数值）。

    参数说明：
        answer: 主 Agent 最终回答文本。
        result: 已装配证据的检索结果。
    返回：
        True 表示回答过短且未引用证据，应回退证据约束合成。
    """
    text = answer.strip()
    if len(text) >= 80:
        return False
    return not _answer_has_evidence_refs(text, result)


def _answer_has_evidence_refs(text: str, result: Any) -> bool:
    """检查回答是否引用了证据（数值 / 个例标题或编号）。

    参数说明：
        text: 主 Agent 最终回答文本。
        result: 已装配证据的检索结果。
    返回：
        True 表示回答包含至少一种证据引用。
    """
    # 去编号输出：不再依赖 [Px] 引用标记（模型被禁止输出编号），
    # 数值（含日期）与个例标题/编号任一命中即视为有依据。
    if re.search(r"\d", text):
        return True
    for case in result.cases:
        if case.title and case.title in text:
            return True
        if case.case_code and case.case_code in text:
            return True
    return False


def _extract_final_answer(messages: list[Any]) -> str:
    """从图输出消息中取最后一条无工具调用的模型回答。

    参数说明：
        messages: graph.invoke() 返回的消息列表。
    返回：
        Deep Agent 的最终回答文本；未找到时返回空串。
    """
    for message in reversed(messages):
        if (
            isinstance(message, AIMessage)
            and message.content
            and not getattr(message, "tool_calls", None)
        ):
            return str(message.content)
    return ""


def _extract_general_sources(messages: list[Any]) -> list[dict[str, Any]]:
    """从开放域工具消息中提取去重后的来源。

    参数说明：
        messages: 开放域 Agent 图返回的消息列表。
    返回：
        title/url/observed_at 来源字典列表，按首次出现顺序去重。
    """
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if str(getattr(message, "name", "") or "") != "web_search":
            continue
        try:
            payload = json.loads(str(message.content or "{}"))
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for source in payload.get("sources") or []:
            if not isinstance(source, dict):
                continue
            url = str(source.get("url") or "")
            key = url or str(source.get("title") or "")
            if not key or key in seen:
                continue
            seen.add(key)
            result.append(source)
    return result
