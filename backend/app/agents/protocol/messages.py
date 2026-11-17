"""A2A（Agent-to-Agent）进程内协议：任务消息与结果消息。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class SubAgentStatus(str, Enum):
    """子 Agent 一次任务执行的结束状态。"""

    COMPLETED = "completed"
    INSUFFICIENT = "insufficient"
    FAILED = "failed"
    BUDGET_EXCEEDED = "budget_exceeded"

    def __str__(self) -> str:
        """保证序列化输出稳定字符串值。"""
        return self.value


@dataclass(frozen=True)
class TaskMessage:
    """主 Agent 发送给子 Agent 的任务消息。

    参数说明：
        task_id: 任务唯一标识。
        agent_id: 目标子 Agent 标识。
        instruction: 自然语言任务说明。
        context: 结构化上下文（槽位、白名单 case_ids 等）。
        budget: 子 Agent 预算（model_calls / steps / deadline 秒数）。
    """

    task_id: str
    agent_id: str
    instruction: str
    context: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全字典。"""
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "instruction": self.instruction,
            "context": self.context,
            "budget": self.budget,
        }


@dataclass
class ResultMessage:
    """子 Agent 返回给主 Agent 的结果消息。

    参数说明：
        task_id: 对应任务标识。
        agent_id: 来源子 Agent 标识。
        status: 结束状态（completed / insufficient / failed / budget_exceeded）。
        evidence: 结构化证据（cases / chunks / images / metrics）。
        reflection: 反思说明（不足原因、可读文本）。
        suggested_next: 建议的下一步子 Agent 标识（可为空）。
        warnings: 执行告警列表。
        stats: 执行统计（model_calls / tool_calls / elapsed_ms）。
    """

    task_id: str = ""
    agent_id: str = ""
    status: SubAgentStatus = SubAgentStatus.COMPLETED
    evidence: dict[str, Any] = field(default_factory=dict)
    reflection: str = ""
    suggested_next: str = ""
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全字典。"""
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "status": str(self.status),
            "evidence": self.evidence,
            "reflection": self.reflection,
            "suggested_next": self.suggested_next,
            "warnings": list(self.warnings),
            "stats": dict(self.stats),
        }

    def record_run(self, run_id: str, elapsed_ms: int) -> dict[str, Any]:
        """生成一条 agent_runs 审计记录（用于响应与日志）。

        参数说明：
            run_id: 调度轮次标识。
            elapsed_ms: 子 Agent 执行耗时（毫秒）。
        """
        return {
            # type=agent：子 Agent 级审计记录，前端 AgentFlowPanel 据此渲染
            # “已完成子Agent”执行流行（此前缺 type 被前端过滤导致执行流显示 0）。
            "type": "agent",
            "run_id": run_id,
            "agent_id": self.agent_id,
            "status": str(self.status),
            "reflection": self.reflection,
            "suggested_next": self.suggested_next,
            "model_calls": self.stats.get("model_calls", 0),
            "tool_calls": self.stats.get("tool_calls", 0),
            "elapsed_ms": elapsed_ms,
            "ended_at": datetime.now(timezone.utc).isoformat(),
        }
