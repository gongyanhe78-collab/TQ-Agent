"""Supervisor Deep Agent 执行期事件回调与 SSE 事件推送。"""

from __future__ import annotations

import ast
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from app.agents.supervisor.extraction import _summarize_run_args


# 第二层：Deep Agent 图执行期实时事件。langchain 工具回调在 write_todos/task/
# 子 Agent 内部工具调用开始/结束时都会触发，我们把它们转成与最终 agent_runs
# 同构的记录（type=plan/delegate/tool），供 SSE 逐步推送到前端执行流面板。
class AgentEventCallbackHandler(BaseCallbackHandler):
    """收集 Deep Agent 图执行期的工具事件并实时推送。

    参数说明：
        emit: 可选回调，收到一条 agent_event 记录时调用（流式场景推到 SSE 队列）；
              None 时仅收集到 events 列表。
    事件记录字段：
        event_id: 工具调用 run_id（同一工具的 running/completed 用同一 id 去重）；
        type: plan / delegate / tool；
        tool: 工具名；agent: 执行主体（supervisor 或子 Agent 名）；
        status: running / completed。
    """

    def __init__(self, emit: Any | None = None) -> None:
        self._emit = emit
        self.events: list[dict[str, Any]] = []
        self._by_id: dict[str, dict[str, Any]] = {}

    def _push(self, record: dict[str, Any]) -> None:
        """按 event_id 去重写入 events（running 原地更新为 completed）并实时推送。"""
        event_id = record.get("event_id") or ""
        if event_id and event_id in self._by_id:
            idx = self.events.index(self._by_id[event_id])
            self.events[idx] = record
        else:
            self.events.append(record)
            if event_id:
                self._by_id[event_id] = record
        if self._emit:
            self._emit(record)

    def on_tool_start(self, serialized, input_str, **kwargs) -> None:
        """工具开始：发出 running 事件。"""
        name = str(serialized.get("name") or "")
        if not name:
            return
        run_id = str(kwargs.get("run_id") or "")
        inputs = _parse_callback_inputs(kwargs.get("inputs") or input_str)
        metadata = kwargs.get("metadata") or {}
        agent = _callback_agent_label(metadata.get("lc_agent_name") or "")
        if name == "write_todos":
            record = {
                "event_id": run_id, "type": "plan", "tool": "write_todos",
                "todos": inputs, "agent": agent, "status": "running",
            }
        elif name == "task":
            record = {
                "event_id": run_id, "type": "delegate", "tool": "task",
                "agent": str(inputs.get("subagent_type") or inputs.get("agent") or ""),
                "task": str(inputs.get("description") or inputs.get("task") or ""),
                "status": "running",
            }
        else:
            record = {
                "event_id": run_id, "type": "tool", "tool": name,
                "args": _summarize_run_args(dict(inputs)),
                "agent": agent, "status": "running",
            }
        self._push(record)

    def on_tool_end(self, output, **kwargs) -> None:
        """工具结束：同一 event_id 原地更新为 completed。"""
        run_id = str(kwargs.get("run_id") or "")
        record = self._by_id.get(run_id)
        if record is None:
            return
        self._push({**record, "status": "completed"})

    def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        """LLM 生成开始：发出 generating running 事件（B3，消除长生成静止感）。

        参数说明：
            serialized: 模型序列化信息（本回调不使用）。
            prompts: 提示词列表（本回调不落事件体，避免上下文膨胀）。
            kwargs: langchain 回调关键字，含 run_id / metadata。
        """
        run_id = str(kwargs.get("run_id") or "")
        if not run_id:
            return
        metadata = kwargs.get("metadata") or {}
        agent = _callback_agent_label(metadata.get("lc_agent_name") or "")
        self._push({
            "event_id": run_id, "type": "generating", "tool": "llm",
            "agent": agent, "status": "running",
        })

    def on_llm_end(self, response, **kwargs) -> None:
        """LLM 生成结束：同一 event_id 原地更新为 completed。"""
        run_id = str(kwargs.get("run_id") or "")
        record = self._by_id.get(run_id)
        if record is None:
            return
        self._push({**record, "status": "completed"})


def _parse_callback_inputs(value: Any) -> dict[str, Any]:
    """把回调 inputs（dict 或 Python 字面量字符串）解析为 dict。"""
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _callback_agent_label(lc_agent_name: str) -> str:
    """把 lc_agent_name 归一化为面板可读的 agent 标签。"""
    name = str(lc_agent_name or "")
    if not name or name == "risk_supervisor_deep_agent":
        return "supervisor"
    return name


def _emit_llm_event(
    on_event: Any | None,
    event_id: str,
    status: str,
    agent: str = "supervisor",
) -> None:
    """向 SSE 推送主 Agent 调用模型的 generating 事件（快速/循环路径可见）。

    说明：
        快速路径/确定性短路的合成阶段不走 Deep 图，langchain 回调不会触发
        on_llm_start/end，这里手动补发 generating 事件，让执行流面板
        能看到“主 Agent 调用模型生成回答”这一行（running → completed 同 id 去重）。
    参数说明：
        on_event: 可选实时事件回调；None 时静默返回。
        event_id: 事件唯一 id（同一模型的 running/completed 用同一 id 去重）。
        status: running / completed。
        agent: 执行主体，默认 supervisor（主 Agent）。
    """
    if on_event is None:
        return
    on_event({
        "event_id": event_id,
        "type": "generating",
        "tool": "llm",
        "agent": agent,
        "status": status,
    })
