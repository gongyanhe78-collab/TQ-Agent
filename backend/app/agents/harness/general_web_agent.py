"""开放域通用联网搜索主 Agent。

该 Agent 只处理本地知识库之外的问题，统一通过 web_search 检索；
多目标、比较与多跳问题由 write_todos 规划后拆成多个原子查询。
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware
from langchain_core.tools import tool

from app.agents.harness.dashscope_chat_model import DashScopeChatModel
from app.agents.harness.cancellation import CancellationMiddleware
from app.agents.harness.stream_model_middleware import StreamModelMiddleware
from app.services.web.search import DashScopeSearchProvider, SearchProvider


_GENERAL_TODO_PROMPT = """## write_todos 工具

多目标、比较、多跳问题必须先规划。每个检索目标必须独立、原子、可验证。
单目标简单问题直接执行，不要写待办。
外部搜索完成后及时更新 todo；todo 更新不属于搜索次数。"""

_GENERAL_TODO_DESCRIPTION = """管理开放域检索计划。需要两个及以上搜索目标时使用；
每个目标应包含对象、时间范围和必要条件。"""

_GENERAL_SYSTEM_PROMPT = """你是开放域实时信息问答主 Agent。

## 执行规则
1. 单目标简单问题直接调用 web_search。
2. 多地点、多对象、比较、分别查询或多跳问题必须先调用 write_todos。
3. 每个独立目标调用一次 web_search，禁止把多个对象合并成一个模糊查询。
4. 查询词必须包含对象、必要的时间范围、地点和指标。
5. 独立查询可在同一轮并行调用。
6. 搜索结果为空或超时时，只允许改写查询一次；不得用模型常识补造事实。
7. 任一目标失败时明确说明缺失部分；全部失败时回答无法确认。
8. 最终只输出中文结论、比较和来源状态，禁止输出思考过程、待办 JSON 或英文过程叙述。"""


@dataclass
class _SearchBudget:
    """单次开放域 Agent 运行期共用的搜索预算状态。"""

    max_searches: int
    used: int = 0
    query_counts: dict[str, int] = field(default_factory=dict)


_SEARCH_BUDGET: ContextVar[_SearchBudget | None] = ContextVar(
    "general_web_search_budget",
    default=None,
)


class RequestScopedSearchGuardMiddleware(AgentMiddleware):
    """在每次 Agent 调用开始时创建新的搜索预算。

    预算只统计 web_search，不统计 write_todos；ContextVar 保证并发请求隔离。

    参数说明：
        max_searches: 单次请求允许的 web_search 调用上限。
        duplicate_limit: 同一查询允许出现的总次数；默认允许原查询加一次重试。
    """

    def __init__(self, max_searches: int = 4, duplicate_limit: int = 2) -> None:
        """初始化请求级搜索守卫。"""
        super().__init__()
        if max_searches <= 0:
            raise ValueError("max_searches 必须大于 0")
        self.max_searches = max_searches
        self.duplicate_limit = duplicate_limit

    def before_agent(self, state: dict[str, Any], runtime: Any) -> None:
        """每次图调用开始前重置本执行上下文中的搜索预算。"""
        _SEARCH_BUDGET.set(
            _SearchBudget(
                max_searches=self.max_searches,
                query_counts={},
                used=0,
            )
        )
        return None


def build_general_web_tools(
    settings: Any,
    chat_client: Any,
    *,
    provider: SearchProvider | None = None,
) -> list[Any]:
    """构建开放域 Agent 的唯一外部工具 web_search。

    参数说明：
        settings: 项目配置，保留用于后续搜索供应商配置。
        chat_client: 默认 DashScope 搜索供应商使用的模型客户端。
        provider: 可注入搜索供应商，供测试或生产替换。
    返回：
        仅包含通用 web_search 的工具列表。
    """
    search_provider = provider or DashScopeSearchProvider(chat_client)

    @tool("web_search")
    def web_search_tool(
        query: str,
        freshness: str = "auto",
        max_results: int = 5,
    ) -> dict:
        """搜索一个独立的外部事实问题；一次只查一个对象或子问题。"""
        normalized = " ".join(str(query or "").split())
        denied = _reserve_search(normalized)
        if denied is not None:
            return denied
        return search_provider.search(
            normalized,
            freshness=freshness,
            max_results=max_results,
        )

    return [web_search_tool]


def build_general_web_agent(
    settings: Any,
    chat_client: Any,
    *,
    tools: list[Any] | None = None,
    provider: SearchProvider | None = None,
    max_searches: int = 4,
) -> Any:
    """构建可规划、可流式、请求级限流的开放域主 Agent。

    参数说明：
        settings: 项目配置。
        chat_client: 当前模型客户端。
        tools: 可选工具列表；为空时只注册通用 web_search。
        provider: 可注入搜索供应商。
        max_searches: 单次请求最多外部搜索次数。
    返回：
        编译后的 LangGraph Agent。
    """
    model_name = (
        getattr(settings, "dashscope_supervisor_model", "")
        or getattr(settings, "dashscope_chat_model", "")
    )
    model = DashScopeChatModel(client=chat_client, model=model_name)
    registered_tools = (
        tools
        if tools is not None
        else build_general_web_tools(settings, chat_client, provider=provider)
    )
    return create_agent(
        model=model,
        tools=registered_tools,
        middleware=[
            RequestScopedSearchGuardMiddleware(max_searches=max_searches),
            TodoListMiddleware(
                system_prompt=_GENERAL_TODO_PROMPT,
                tool_description=_GENERAL_TODO_DESCRIPTION,
            ),
            CancellationMiddleware(),
            StreamModelMiddleware(),
        ],
        system_prompt=_GENERAL_SYSTEM_PROMPT,
        name="general_web_agent",
    )


def _reserve_search(query: str) -> dict[str, Any] | None:
    """为一次 web_search 预占请求级预算。

    参数说明：
        query: 已去除多余空白的查询。
    返回：
        None 表示允许；否则返回可直接交给模型的错误工具结果。
    """
    budget = _SEARCH_BUDGET.get()
    if budget is None:
        return None
    if not query:
        return {
            "ok": False,
            "query": "",
            "error_type": "empty_query",
            "retryable": False,
            "results": [],
        }
    normalized_key = query.casefold()
    duplicate_count = budget.query_counts.get(normalized_key, 0)
    if duplicate_count >= 2:
        return {
            "ok": False,
            "query": query,
            "error_type": "duplicate_query",
            "retryable": False,
            "message": "相同查询已执行两次，禁止继续重复搜索。",
            "results": [],
        }
    if budget.used >= budget.max_searches:
        return {
            "ok": False,
            "query": query,
            "error_type": "search_budget_exceeded",
            "retryable": False,
            "message": f"本次请求 web_search 次数已达上限（{budget.max_searches} 次）。",
            "results": [],
        }
    budget.used += 1
    budget.query_counts[normalized_key] = duplicate_count + 1
    return None


__all__ = [
    "RequestScopedSearchGuardMiddleware",
    "build_general_web_agent",
    "build_general_web_tools",
]
