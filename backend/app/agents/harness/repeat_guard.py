"""Deep Agents 子 Agent 循环收敛守卫：检测重复工具调用并强制收尾。

背景：Deep Agents 图的递归上限极大，子 Agent（如 milvus_agent）在提示词
没有收敛约束时会陷入"相同参数反复检索"的失控循环（曾出现 25 轮、
烧掉约 1m tokens 的 trace）。本中间件挂在子 Agent 的 middleware 字段上，
在 after_model 阶段比较相邻两次工具调用的 (tool, args)：
- 完全相同 → 判定"未根据上次失败调整"，计数 +1，达到阈值即注入错误提示强制收尾；
- 参数有变化 → 计数清零（视为"根据上次失败调整"的正常循环，不误伤）；
- 累计工具调用超上限 → 强制收尾。
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage


class RepeatCallGuardMiddleware(AgentMiddleware[Any, Any, Any]):
    """拦截子 Agent 失控循环：重复调用或超轮数时强制收尾。

    参数说明：
        max_rounds: 单个子 Agent 允许的最大工具调用总轮数，超限强制收尾。
        duplicate_threshold: 相邻两次工具调用参数完全相同（未根据上次失败调整）
            连续出现次数达到该阈值时，注入错误提示强制收尾。
        agent_label: 错误提示文案中的 Agent 名称（便于模型理解）。
    """

    def __init__(
        self,
        max_rounds: int = 4,
        duplicate_threshold: int = 2,
        agent_label: str = "子 Agent",
    ) -> None:
        self.max_rounds = max_rounds
        self.duplicate_threshold = duplicate_threshold
        self.agent_label = agent_label
        # 实例级状态：跨多轮模型调用持续（中间件实例与子 Agent 图绑定）。
        self._last_call: tuple[str, dict[str, Any]] | None = None
        self._duplicate_count = 0
        self._total_calls = 0

    def after_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any] | None:
        """在模型产出工具调用后检查重复，返回错误 ToolMessage 或 None。

        参数说明：
            state: 当前 Agent 状态（含 messages 列表）。
            runtime: LangGraph 运行期对象（本守卫不使用）。
        返回：
            需要强制收尾时返回 {"messages": [error ToolMessage]}；
            否则返回 None 让正常循环继续。
        """
        messages = state.get("messages") or []
        if not messages:
            return None
        last_ai = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage)), None
        )
        if not last_ai or not last_ai.tool_calls:
            return None
        call = last_ai.tool_calls[0]
        name = str(call.get("name") or "")
        args = dict(call.get("args") or {})
        call_id = str(call.get("id") or "")
        if not call_id:
            call_id = f"guard-{name}-{self._total_calls}"

        self._total_calls += 1
        current = (name, args)
        if current == self._last_call:
            self._duplicate_count += 1
        else:
            self._duplicate_count = 0
        self._last_call = current

        # 1) 相同参数连续重复达阈值：判定未根据上次结果调整，强制收尾。
        if self._duplicate_count >= self.duplicate_threshold:
            content = (
                f"Error: 检测到你刚刚已用完全相同的参数调用过 {name}，"
                "检索结果没有变化。禁止再以相同参数重复调用。"
                "请基于已有检索结果直接给出最终结论；"
                "若确实需要补充检索，必须更换有意义的参数"
                "（新灾种/新区域/新时间窗/补充上次缺失的条件）。"
            )
            return {
                "messages": [
                    ToolMessage(content=content, tool_call_id=call_id, status="error")
                ]
            }
        # 2) 累计工具调用超上限：强制收尾，避免烧 token。
        if self._total_calls > self.max_rounds:
            content = (
                f"Error: {self.agent_label} 工具调用已达上限（{self.max_rounds} 次），"
                "请立即停止调用工具，基于已有结果直接给出最终结论。"
            )
            return {
                "messages": [
                    ToolMessage(content=content, tool_call_id=call_id, status="error")
                ]
            }
        return None


__all__ = ["RepeatCallGuardMiddleware"]
