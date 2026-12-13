"""Deep Agents 委派收尾收敛守卫：子 Agent 返回后禁止冗余规划/无关检索。

背景：主 Agent 在收到子 Agent 委派结果后仍会自由发挥地连续 write_todos /
pg_find_cases / milvus_search_chunks，导致收尾阶段绕圈（P1 实测中曾出现
委派返回后再连续 2 次 write_todos + 2 次 pg_find_cases + 多次模型调用，
烧掉约 32s）。本中间件挂在主 Agent 上，在 after_model 阶段做硬性收敛：
- 规则 A：write_todos 整个任务只允许调用一次（计划建立后禁止再规划）；
- 规则 B：某个子 Agent 委派已返回后，禁止再做与委派无关的检索
  （pg_find_cases / pg_count_cases / milvus_search_chunks / object_lookup_images），
  强制直接基于结构化结果给出最终回答；
- 明确不拦截：task 委派本身（多目标问题可能还要委派第二个子 Agent）、
  纯文本回答（无工具调用）、委派之前的正常检索/规划。

守卫状态从当前 invoke 的 messages 中实时统计（而非中间件实例字段），
因此天然按会话/任务隔离，与 RepeatCallGuardMiddleware 一致，避免跨会话误伤。
"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage

# 子 Agent 返回后默认禁止调用的检索类工具（无关检索会扩大上下文、烧 token）。
_RETRIEVAL_TOOLS: frozenset[str] = frozenset({
    "pg_find_cases", "pg_count_cases", "milvus_search_chunks", "object_lookup_images",
})


class DelegationTailGuardMiddleware(AgentMiddleware[Any, Any, Any]):
    """委派收尾收敛守卫：write_todos 全任务一次 + 子 Agent 返回后禁止无关检索。

    参数说明：
        agent_label: 错误提示文案中的 Agent 名称。
        allowed_retrievals_after_delegate: 子 Agent 返回后仍允许的检索类工具
            白名单（默认空，即全部禁止；多 Agent 编排场景可按需放行）。
    """

    def __init__(
        self,
        agent_label: str = "主 Agent",
        allowed_retrievals_after_delegate: frozenset[str] | None = None,
    ) -> None:
        self.agent_label = agent_label
        self.allowed_retrievals_after_delegate = (
            allowed_retrievals_after_delegate or frozenset()
        )

    def after_model(
        self,
        state: dict[str, Any],
        runtime: Any,
    ) -> dict[str, Any] | None:
        """在模型产出工具调用后检查委派收尾收敛，返回错误 ToolMessage 或 None。

        参数说明：
            state: 当前 Agent 状态（含 messages 列表）。
            runtime: LangGraph 运行期对象（本守卫不使用）。
        返回：
            需要强制收尾时返回 {"messages": [error ToolMessage]}；
            否则返回 None 让正常循环继续。
        """
        messages = state.get("messages") or []
        latest_calls = _latest_tool_calls(messages)
        if not latest_calls:
            # 模型未调用工具（准备直接给结论）时不应拦截。
            return None
        # 优先检查最后一个模型产出中的每个工具调用，任一命中规则即拦截。
        for call in latest_calls:
            name = str(call.get("name") or "")
            call_id = str(call.get("id") or "")
            if not call_id:
                call_id = f"tail-guard-{name}-{len(messages)}"
            blocked, content = self._blocked_reason(name, messages)
            if blocked:
                return {
                    "messages": [
                        ToolMessage(content=content, tool_call_id=call_id, status="error")
                    ]
                }
        return None

    def _blocked_reason(
        self,
        name: str,
        messages: list[Any],
    ) -> tuple[bool, str]:
        """判断当前工具调用是否命中收敛规则，返回 (是否拦截, 错误文案)。"""
        # 规则 A：write_todos 整个任务只允许一次（计划建立后禁止再规划）。
        if name == "write_todos" and _count_tool_calls(messages, "write_todos") > 1:
            return True, (
                f"检测到你已调用过 write_todos（计划已建立），禁止再次规划。"
                f"请直接基于已有证据给出最终回答，不要再调用 write_todos。"
            )
        # 规则 B：子 Agent 委派已返回后，禁止做与委派无关的检索。
        if (
            name in _RETRIEVAL_TOOLS
            and name not in self.allowed_retrievals_after_delegate
            and _has_delegate_returned(messages)
        ):
            return True, (
                f"子 Agent 已返回结构化结果，禁止再做无关检索（{name}）。"
                f"请直接基于 matched_cases / forecast_summary / forecast_tips "
                f"给出最终回答，不要再调用任何工具。"
            )
        return False, ""


def _latest_tool_calls(messages: list[Any]) -> list[dict[str, Any]]:
    """取最后一个模型产出（AI 消息）的全部工具调用。

    参数说明：
        messages: Agent 状态中的消息列表。
    返回：
        [{name, args, id}, ...]；模型未产出工具调用时返回空列表。
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.tool_calls:
            return list(message.tool_calls)
    return []


def _count_tool_calls(messages: list[Any], tool_name: str) -> int:
    """统计整个会话中某个工具被调用的次数。

    参数说明：
        messages: Agent 状态中的消息列表。
        tool_name: 目标工具名（如 write_todos）。
    返回：
        该工具的总调用次数。
    """
    count = 0
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if str(call.get("name") or "") == tool_name:
                    count += 1
    return count


def _has_delegate_returned(messages: list[Any]) -> bool:
    """判断是否已有子 Agent 委派返回。

    deepagents 的同步 task 工具返回普通 ToolMessage（content 为子 Agent 最后
    一条文本回复），其 tool_call_id 对应主 Agent 产出 task 调用的 id。这里用
    与 _extract_deep_evidence 相同的识别机制：先收集所有 task 调用 id，再检查
    是否有 ToolMessage 命中这些 id。

    参数说明：
        messages: Agent 状态中的消息列表。
    返回：
        True 表示至少一个子 Agent 的委派结果已返回。
    """
    call_ids: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if str(call.get("name") or "") == "task":
                    call_id = str(call.get("id") or "")
                    if call_id:
                        call_ids.add(call_id)
    if not call_ids:
        return False
    for message in messages:
        if isinstance(message, ToolMessage):
            if str(getattr(message, "tool_call_id", "") or "") in call_ids:
                return True
    return False


__all__ = ["DelegationTailGuardMiddleware"]
