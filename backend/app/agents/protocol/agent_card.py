"""A2A（Agent-to-Agent）进程内协议：AgentCard 能力描述模型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentCard:
    """子 Agent 的能力描述卡片，供主 Agent 与 LLM 调度决策使用。

    参数说明：
        agent_id: 稳定标识，如 pg_agent / milvus_agent / object_agent。
        display_name: 展示名称。
        description: 一句话职责说明。
        capabilities: 能力要点列表，写入 AgentCard JSON 供 LLM 阅读。
        tools: 该子 Agent 暴露的确定性工具名列表。
        budget_hint: 建议的模型调用上限（子 Agent 预算提示）。
        input_schema: 任务消息输入字段说明（人类可读）。
        output_schema: 结果消息输出字段说明（人类可读）。
        examples: few-shot 正例/反例，帮助 LLM 正确选择该子 Agent。
    """

    agent_id: str
    display_name: str
    description: str
    capabilities: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    budget_hint: int = 2
    input_schema: str = ""
    output_schema: str = ""
    examples: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的卡片字典。"""
        return {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "description": self.description,
            "capabilities": list(self.capabilities),
            "tools": list(self.tools),
            "budget_hint": self.budget_hint,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "examples": list(self.examples),
        }
