"""主 Agent（Supervisor）预算与终止机制。

参照 `codex/evaluation-optimization` 分支 `unified_chat/orchestration_models.py`
精简实现：只保留本项目运行期需要的预算字段与终止语义。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class TerminationReason(str, Enum):
    """请求结束或预算终止的固定原因集合。"""

    COMPLETED = "completed"
    TIMEOUT = "timeout"
    CANCELLED_BY_CLIENT = "cancelled_by_client"
    STEP_BUDGET_EXCEEDED = "step_budget_exceeded"
    MODEL_CALL_BUDGET_EXCEEDED = "model_call_budget_exceeded"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    TOOL_FAILED = "tool_failed"
    INTERNAL_ERROR = "internal_error"

    def __str__(self) -> str:
        """保证枚举在序列化和日志中输出稳定字符串值。"""
        return self.value


@dataclass(frozen=True)
class AgentBudget:
    """单个请求的 Agent 执行预算，字段保持不可变。

    参数说明：
        max_seconds: 全请求截止时长（秒）。
        max_steps: 主 Agent ReAct 循环最大轮数。
        max_model_calls: LLM 调用上限（意图 + 反思 + 合成 + 审查）。
        step_timeout_seconds: 单步（含模型调用）超时秒数。
        allowed_tools: 允许调用的工具名集合；None 表示不限制。
    """

    max_seconds: float = 60.0
    max_steps: int = 4
    max_model_calls: int = 5
    step_timeout_seconds: float = 20.0
    allowed_tools: frozenset[str] | None = None

    @classmethod
    def from_settings(cls, settings: Any) -> "AgentBudget":
        """从 Settings 读取预算字段并构造固定预算。

        参数说明：
            settings: 项目配置对象；缺失字段使用默认值。
        """
        return cls(
            max_seconds=float(getattr(settings, "agent_max_seconds", 60)),
            max_steps=int(getattr(settings, "agent_max_steps", 4)),
            max_model_calls=int(getattr(settings, "agent_max_model_calls", 5)),
            step_timeout_seconds=float(
                getattr(settings, "agent_step_timeout_seconds", 20)
            ),
        )


class BudgetTermination(Exception):
    """表示请求越过取消、超时或预算边界。"""

    def __init__(self, reason: TerminationReason, message: str = "") -> None:
        self.reason = reason
        super().__init__(message or reason.value)

    @property
    def termination_reason(self) -> str:
        """返回可直接写入响应与审计的固定字符串。"""
        return self.reason.value


@dataclass(slots=True)
class SubtaskExecutionState:
    """单个子 Agent 任务的执行状态快照。

    参数说明：
        subtask_id: 子任务唯一标识。
        agent_id: 子 Agent 标识。
        status: 状态（running / completed / insufficient / failed / cancelled）。
        termination_reason: 终止原因字符串。
        model_calls: 已消耗的模型调用数。
        tool_calls: 已消耗的工具调用数。
        elapsed_ms: 执行耗时（毫秒）。
    """

    subtask_id: str = ""
    agent_id: str = ""
    status: str = "running"
    termination_reason: str = ""
    model_calls: int = 0
    tool_calls: int = 0
    elapsed_ms: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class BudgetTracker:
    """请求级预算计数器：配合 AgentBudget 做实时超限判断。

    参数说明：
        budget: 固定的 AgentBudget。
        started_at: 请求开始时间戳（time.monotonic）。
        model_calls: 已用模型调用数。
        tool_calls: 已用工具调用数。
        steps: 已用循环轮数。
    """

    budget: AgentBudget
    started_at: float = field(default_factory=time.monotonic)
    model_calls: int = 0
    tool_calls: int = 0
    steps: int = 0
    cancel_event: Any | None = None

    def elapsed_seconds(self) -> float:
        """返回请求已执行秒数。"""
        return time.monotonic() - self.started_at

    def check(self) -> None:
        """在每步开始前校验预算；超限抛出 BudgetTermination。"""
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise BudgetTermination(TerminationReason.CANCELLED_BY_CLIENT)
        if self.elapsed_seconds() > self.budget.max_seconds:
            raise BudgetTermination(TerminationReason.TIMEOUT)
        if self.steps >= self.budget.max_steps:
            raise BudgetTermination(TerminationReason.STEP_BUDGET_EXCEEDED)
        if self.model_calls >= self.budget.max_model_calls:
            raise BudgetTermination(TerminationReason.MODEL_CALL_BUDGET_EXCEEDED)

    def count_model_call(self) -> None:
        """记录一次模型调用。"""
        self.model_calls += 1

    def count_tool_call(self) -> None:
        """记录一次工具调用。"""
        self.tool_calls += 1

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全统计字典。"""
        return {
            "steps": self.steps,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "elapsed_ms": int(self.elapsed_seconds() * 1000),
        }
