"""Deep Agents 循环收敛守卫：检测重复工具调用并强制收尾。

背景：Deep Agents 图的递归上限极大，Agent（如 milvus_agent）在提示词
没有收敛约束时会陷入"相同参数反复检索"的失控循环（曾出现 25 轮、
烧掉约 1m tokens 的 trace）。本中间件挂在 Agent 的 middleware 字段上，
在 after_model 阶段从当前会话消息中统计工具调用：
- 连续多次 (tool, args) 完全相同 → 判定"未根据上次失败调整"，达到阈值
  即注入错误提示强制收尾；
- 参数有变化 → 视为"根据上次失败调整"的正常循环，不误伤；
- 累计工具调用超上限 → 强制收尾（stop_when_useful=True 且最近一次调用
  已返回非空结果时豁免，避免"拿到有效证据还被掐断"）。

说明：守卫状态从当前 invoke 的 messages 中实时统计（而非中间件实例字段），
因此天然按会话/任务隔离。主 Agent 图与子 Agent 图均为进程级单例、跨会话
复用，若用实例字段累计会导致"上一个会话的计数误伤本次调用"（曾出现
milvus_agent 一次工具都没调就因历史累计上限被强制收尾、返回编造内容）。
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage


class RepeatCallGuardMiddleware(AgentMiddleware[Any, Any, Any]):
    """拦截失控循环：重复调用或超轮数时强制收尾（无状态，按会话隔离）。

    参数说明：
        max_rounds: 单次任务内允许的最大工具调用总轮数，超限强制收尾。
        duplicate_threshold: 连续相同参数（未根据上次失败调整）达到该次数时，
            注入错误提示强制收尾。
        stop_when_useful: 达到 max_rounds 时，若最近一次工具调用已返回非空
            结果，则豁免"超上限"强制收尾（检索类子 Agent 使用）。
        agent_label: 错误提示文案中的 Agent 名称（便于模型理解）。
    """

    def __init__(
        self,
        max_rounds: int = 4,
        duplicate_threshold: int = 2,
        agent_label: str = "子 Agent",
        stop_when_useful: bool = False,
    ) -> None:
        self.max_rounds = max_rounds
        self.duplicate_threshold = duplicate_threshold
        self.agent_label = agent_label
        self.stop_when_useful = stop_when_useful

    def after_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any] | None:
        """在模型产出工具调用后检查重复/超限，返回错误 ToolMessage 或 None。

        参数说明：
            state: 当前 Agent 状态（含 messages 列表）。
            runtime: LangGraph 运行期对象（本守卫不使用）。
        返回：
            需要强制收尾时返回 {"messages": [error ToolMessage]}；
            否则返回 None 让正常循环继续。
        """
        messages = state.get("messages") or []
        calls = _collect_tool_calls(messages)
        if not calls:
            return None
        name, _args, call_id = calls[-1]
        if not call_id:
            call_id = f"guard-{name}-{len(calls)}"

        # 1) 相同参数连续重复达阈值：判定未根据上次结果调整，强制收尾。
        consecutive = _count_consecutive_duplicates(calls)
        if consecutive >= self.duplicate_threshold:
            content = (
                f"Error: 检测到你刚刚已用完全相同的参数连续调用 {consecutive} 次 {name}，"
                "检索结果没有变化。禁止再以相同参数重复调用。"
                "请基于已有检索结果直接给出最终结论；"
                "若确实需要补充检索，必须更换有意义的参数"
                "（新灾种/新区域/新时间窗/补充上次缺失的条件），"
                "并检查参数是否从任务文本白名单逐字符原样复制（尤其 case_id 是否完整）。"
            )
            return {
                "messages": [
                    ToolMessage(content=content, tool_call_id=call_id, status="error")
                ]
            }
        # 2) 累计工具调用超上限：强制收尾，避免烧 token。
        if len(calls) > self.max_rounds:
            # 检索类子 Agent：最近一次调用已返回有效结果时不强制收尾，
            # 避免"已拿到证据还被掐断"导致编造回答。
            if self.stop_when_useful and _last_tool_message_useful(messages):
                return None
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


def _collect_tool_calls(
    messages: list[Any],
) -> list[tuple[str, dict[str, Any], str]]:
    """从消息列表中提取每个模型产出（AI 消息）的第一个工具调用。

    参数说明：
        messages: Agent 状态中的消息列表。
    返回：
        [(工具名, 参数 dict, 调用 id)]，与旧实现"只比较相邻两次模型产出
        的第一个工具调用"语义一致。
    """
    calls: list[tuple[str, dict[str, Any], str]] = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            call = message.tool_calls[0]
            calls.append(
                (
                    str(call.get("name") or ""),
                    dict(call.get("args") or {}),
                    str(call.get("id") or ""),
                )
            )
    return calls


def _count_consecutive_duplicates(
    calls: list[tuple[str, dict[str, Any], str]],
) -> int:
    """统计末尾连续且 (tool, args) 完全相同的工具调用次数。

    参数说明：
        calls: _collect_tool_calls 的返回列表。
    返回：
        从最后一条往前数，连续与最后一条相同的条数（至少 1）。
    """
    if not calls:
        return 0
    last = (calls[-1][0], calls[-1][1])
    count = 1
    for item in reversed(calls[:-1]):
        if (item[0], item[1]) == last:
            count += 1
        else:
            break
    return count


def _last_tool_message_useful(messages: list[Any]) -> bool:
    """最近一次工具执行是否返回了非空、非错误结果。

    参数说明：
        messages: Agent 状态中的消息列表。
    返回：
        True 表示最近一次工具调用有有效输出（content 非空且非错误）。
    """
    for message in reversed(messages):
        if isinstance(message, ToolMessage):
            content = str(message.content or "").strip()
            if not content:
                return False
            status = str(getattr(message, "status", "") or "")
            if status == "error":
                return False
            lowered = content.lower()
            if lowered.startswith("error") or "validation error" in lowered:
                return False
            return True
    return False


__all__ = ["RepeatCallGuardMiddleware"]
