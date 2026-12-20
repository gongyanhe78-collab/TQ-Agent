"""Deep Agents 生产主 Agent 与基础 Agent 的构建工厂。"""

from __future__ import annotations

from typing import Any

from app.agents.harness.dashscope_chat_model import DashScopeChatModel
from app.agents.harness.delegation_tail_guard import DelegationTailGuardMiddleware
from app.agents.harness.repeat_guard import RepeatCallGuardMiddleware
from app.agents.harness.runtime_tools import build_runtime_tools
from app.agents.harness.subagent_specs import build_subagent_specs
from app.core.config import Settings
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever


# 中文版 write_todos 规划提示：替换 langchain 默认英文 TodoListMiddleware 提示，
# 让主 Agent 在规划语境下也用中文表达，降低最终回答里混入英文过程叙述的概率。
_WRITE_TODOS_SYSTEM_PROMPT = """## write_todos 工具

你有 write_todos 工具，用于规划和管理复杂任务。多步骤任务用它拆解并跟踪每一步；
简单任务（几步即可完成）直接执行，不要使用本工具（写待办会浪费时间和 token）。

## 使用要点
  - 调用 write_todos 时必须携带 todos 参数（待办数组），缺失 todos 字段会被校验拒绝；参数 JSON 示例：{"todos": [{"status": "in_progress", "content": "第一步"}]}；
- 开始某一步前先把它标记为 in_progress；完成一步后立即标记 completed，不要攒批；
- write_todos 每轮只能调用一次，禁止并行多次调用；
- 执行中可根据新信息修订清单，但不要改动已完成步骤。

## 收尾要求
全部工作完成后，在最后一次 write_todos 调用的下一条消息里给出最终答案；
最终答案必须用中文直接给结论正文，禁止输出思考过程、英文叙述或待办清单 JSON 回显。"""

_WRITE_TODOS_TOOL_DESCRIPTION = """使用该工具创建并管理当前任务的待办清单，用于拆解和跟踪多步骤复杂任务。

## 何时使用
1. 任务需要 3 步以上（多步统计、检索、委派等）；
2. 任务复杂，需要规划或多次操作；
3. 需要根据中间结果修订后续步骤时。
简单任务（少于 3 步）不要用本工具，直接执行。

## 使用方式
  1. 调用时必须传入 todos 参数（必填），示例：
     {"todos": [{"status": "in_progress", "content": "定位个例"}]}；
1. 开始某一步前，先把它标记为 in_progress；
2. 完成一步后立即标记 completed，并补充发现的新步骤；
3. 可一次更新多条，但 write_todos 每轮只调用一次，禁止并行多次调用；
4. 不要改动已完成步骤。

## 状态说明
- pending：未开始；in_progress：进行中（可多个）；completed：已完成；
- 除非全部完成，否则至少保留一个 in_progress；
- 只有真正完成才标 completed；被阻塞或部分完成时保持 in_progress。

## 收尾要求
全部完成后，在最后一次 write_todos 调用的下一条消息里直接给出最终答案；
最终答案用中文，只写用户要看的结论正文（数据、表格、结论），
不要写过程叙述，不要回显待办清单 JSON。"""


_PRODUCTION_SYSTEM_PROMPT = """你是山西省气象灾害个例智能问答系统的主 Agent（Supervisor）。
你的职责：拆解用户问题 → 规划步骤（write_todos）→ 调用工具或委派子 Agent 收集证据 → 汇总回答。

## 可用能力
- 直接工具：
  - pg_find_cases：按灾种/区域/年份/日期/指标结构化检索个例（PostgreSQL 权威事实）。
  - pg_count_cases：确定性计数/分组（返回 total 与 groups）。
  - milvus_search_chunks：PDF 原文稠密+稀疏混合检索，可传 case_ids 白名单缩小范围。
  - object_lookup_images：按个例与灾种读取图件与访问 URL。
- 子 Agent（隔离模式，只处理委派任务）：
  - pg_agent：PostgreSQL 结构化检索与计数。
  - milvus_agent：原文混合检索（站点级细节、数值出处）。
  - object_agent：图件装配。
  - smart_case_match_agent：相似个例匹配（用户给出【当前/新发生的灾害过程】并要求分析/预警/预报/参考时委派，如"实况+帮我分析并作出预警"；统计计数不委派）。
- write_todos：多步任务先写计划，每完成一步立即标记 completed。

## 执行规则
0. 工具优先：任何回答都必须先调用至少一次工具（write_todos / pg_find_cases / 委派子 Agent）
   拿到证据后才允许输出最终回答；在没有调用任何工具之前，禁止输出"我需要/首先/接下来/计划"
   之类的文本。若你准备输出"我需要…"这类未完成语句，说明你还没执行，请先调用工具。
1. 先理解问题。需要三步以上（如"先统计次数再查各过程实况"）时，先用 write_todos 拆解计划；
   简单问题直接执行，不要为单步任务写计划。
2. 结构化条件明确（灾种/区域/年份/日期/指标）时，优先用 pg_find_cases / pg_count_cases 定位个例；
   计数以 pg_count_cases 的 total 与 groups 为准，绝不自行估算。
   用户没提到的结构化条件不要补：只有 query 显式给出灾种/区域/指标时才填对应参数；
   没有灾种就是统计全部，disasters 传空列表，禁止自行枚举灾种。
   多目标比较问题中，每个时间窗独立查询，参数只填该时间窗自己明确的条件；
   禁止把前一个时间窗的灾种列表复制到另一个时间窗（不同月份灾种不同，如 7 月有高温、1 月没有）。
   pg_count_cases 返回 window_total / suggested_missing_disasters 时，先核对 total 与 window_total；
   若 total < window_total，说明灾种条件漏了，按 suggested_missing_disasters 补全灾种后重新统计。
3. 需要原文站点级细节（哪个站最高、具体数值出处）时，委派 milvus_agent 检索原文；
   已定位个例时必须把 case_ids 白名单传给 milvus_search_chunks 缩小范围。
4. 需要图件时，委派 object_agent。
5. 禁止生成自由 SQL；所有查询只能通过上述契约工具完成。
6. 最终回答必须用中文直接给出用户要的结论（数量、灾种、地点、数值、过程实况等）；
   禁止在最终回答中输出思考过程、英文叙述、write_todos 计划 JSON 回显或"已完成"之类的确认语；
   最终消息只包含用户要看的结论正文，并在最后一条消息给出，不要在最后一条消息前结束。
   禁止在最终回答中出现任何引用编号（如 P1、C1、R1、I1），引用出处用个例名称、实际发生日期或原文标题表述。
7. 委派目标只能是子 Agent：pg_agent / milvus_agent / object_agent / smart_case_match_agent；
   工具（pg_find_cases / pg_count_cases / milvus_search_chunks / object_lookup_images）只能直接调用，禁止把工具名当作委派目标（deepagents 会拒绝）。
8. case_id 必须从任务文本【强制白名单/个例白名单】中逐字符原样复制，禁止手写、缩写、改写；
   若工具返回空结果，先检查 case_id 是否与白名单完全一致，再更换参数或委派 pg_agent 交叉核对，禁止用完全相同参数重复调用同一工具（守卫会拦截）。
9. 相似个例匹配（smart_case_match_agent）委派返回后：直接基于其结构化结果（matched_cases / forecast_summary / forecast_tips）写最终回答；禁止在拿到结果后再做 milvus_search_chunks / 重复 write_todos / 重新委派同类子 Agent。
10. 相似个例的明细（标题/日期/相似度/匹配理由/参考经验/关键差异）交给结构化小节（页面按 matched_cases 自动分三段展示），最终回答正文聚焦过程定性、机制分析、风险研判与预警建议，不要逐条重复罗列 Top3 明细。
11. 跨轮指代（用户说「上面/刚才/上次/这几次/那次」）：用户指代的是上一轮会话中已经定位的个例。
   以任务文本【上一轮指代个例（强制白名单）】中的 case_ids 为唯一依据：
   - 只允许分析白名单内的个例，禁止按日期窗/灾种重新全库检索，禁止扩大到白名单之外；
   - 委派 milvus_agent / object_agent 时，case_ids 必须等于该白名单；
   - 白名单为空时，先检索并明确告知用户当前可用个例，不要臆测。"""


def build_production_agent(
    settings: Settings,
    chat_client: Any,
    tools: list[Any] | None = None,
    retriever: MilvusHybridRetriever | None = None,
    embedding_client: DashScopeEmbeddingClient | None = None,
    reranker: DashScopeRerankClient | None = None,
    prompt_resolver: Any | None = None,
    system_prompt: str | None = None,
) -> Any:
    """创建生产级 Deep Agents 主 Agent（plan + 子 Agent 委派 + LangGraph 状态机图）。

    参数说明：
        settings: 项目配置。
        chat_client: 现有 DashScopeChatClient。
        tools: langchain tools；为空时自动注册白名单工具。
        retriever/embedding_client/reranker: 进程级共享客户端，避免重复建连；
            为空时在 build_runtime_tools 内按需新建。
        prompt_resolver: 可选 PromptRegistry；提供 get_prompt(name)，用于从版本库
            解析主 Supervisor 提示词，缺失/禁用时回退内置常量。
        system_prompt: 显式指定主 Supervisor 提示词（A/B B 版使用）；非空时跳过
            prompt_resolver 解析，直接使用该提示词。
    返回：
        deepagents 编译后的 CompiledStateGraph；调用 agent.invoke({"messages": [...]})。
        主 Agent 自带 TodoListMiddleware（write_todos 计划工具）与 3 个隔离子 Agent。
    """
    from deepagents import create_deep_agent
    from langchain.agents.middleware import TodoListMiddleware
    from app.agents.harness.stream_model_middleware import StreamModelMiddleware
    from app.agents.harness.cancellation import CancellationMiddleware

    # 模型分层：主 Agent 用更强的模型（意图识别/规划），子 Agent 用默认对话模型。
    # 主 Agent 不再显式传 model（model=None），改由 DashScopeChatClient 按请求级
    # supervisor 槽位灰度解析；无灰度配置时回退 dashscope_supervisor_model，
    # 为空/不可用时回退 dashscope_chat_model，保证可用（与旧行为一致）。
    main_chat_model = DashScopeChatModel(
        client=chat_client,
        model=None,
        model_role="supervisor",
    )
    sub_chat_model = DashScopeChatModel(
        client=chat_client,
        model=None,
        model_role="chat",  # 灰度：客户端按请求解析默认对话模型
    )
    runtime_tools = tools if tools is not None else build_runtime_tools(
        settings,
        embedding_client=embedding_client,
        retriever=retriever,
        reranker=reranker,
    )
    # 阶段12：统一工具注册表——自建工具 + MCP 工具（外部 MCP 失败自动隔离）。
    from app.agents.tools.registry import build_tool_registry
    runtime_tools = build_tool_registry(settings, runtime_tools).all_tools()

    subagents = build_subagent_specs(settings, runtime_tools)
    # 每个子 Agent 绑定子模型（qwen3.7-flash），主 Agent 用 supervisor_model（qwen3.8-flash）。
    subagents = [
        {**spec, "model": sub_chat_model}
        for spec in subagents
    ]
    # 主 Agent 直接工具不暴露 smart_case_match_search（只作为子 Agent 白名单工具），
    # 避免相似个例匹配这类长管线被主 Agent 当成普通工具直接调用而绕过子 Agent 上下文。
    main_tools = [item for item in runtime_tools if item.name != "smart_case_match_search"]
    # 阶段7：主提示词优先从 Prompt 版本库解析（缺失/禁用时回退内置常量）。
    main_system_prompt = _PRODUCTION_SYSTEM_PROMPT
    if system_prompt is not None:
        # A/B B 版：调用方显式指定提示词，跳过版本库解析。
        main_system_prompt = system_prompt
    elif prompt_resolver is not None:
        try:
            registered = prompt_resolver.get_prompt("supervisor.main")
        except Exception:  # noqa: BLE001 - 版本库异常回退内置提示词
            registered = None
        if registered is not None:
            main_system_prompt = str(registered.get("content") or _PRODUCTION_SYSTEM_PROMPT)
    return create_deep_agent(
        model=main_chat_model,
        tools=main_tools,
        middleware=[TodoListMiddleware(
            system_prompt=_WRITE_TODOS_SYSTEM_PROMPT,
            tool_description=_WRITE_TODOS_TOOL_DESCRIPTION,
        ), CancellationMiddleware(), StreamModelMiddleware(),
        RepeatCallGuardMiddleware(
            max_rounds=5, duplicate_threshold=2, agent_label="主Agent"
        ),
        # P2：委派收尾收敛——write_todos 全任务一次 + 子 Agent 返回后禁止无关检索，
        # 消除"委派结果已到手仍连续规划/查库"的收尾绕圈（P1 实测约 32s）。
        DelegationTailGuardMiddleware(),],
        subagents=subagents,
        system_prompt=main_system_prompt,
        name="risk_supervisor_deep_agent",
    )



def build_deep_agent(
    settings: Settings,
    chat_client: Any,
    tools: list[Any] | None = None,
    system_prompt: str = "",
) -> Any:
    """创建 Deep Agents 可运行 agent（PoC）。

    参数说明：
        settings: 项目配置。
        chat_client: 现有 DashScopeChatClient。
        tools: langchain tools；为空时自动注册白名单工具。
        system_prompt: 系统提示词。
    返回：
        deepagents 编译后的 LangGraph agent；调用 agent.invoke({"messages": [...]})。
    """
    from deepagents import create_deep_agent

    chat_model = DashScopeChatModel(client=chat_client)
    registered = tools if tools is not None else build_runtime_tools(settings)
    prompt = system_prompt or (
        "你是山西省气象灾害个例分析助手。"
        "优先用 pg_find_cases 做结构化检索定位个例；"
        "需要原文站点细节时用 milvus_search_chunks（可传 case_ids 白名单）；"
        "涉及图件时用 object_lookup_images。只允许调用白名单内的只读工具。"
    )
    return create_deep_agent(
        model=chat_model,
        tools=registered,
        system_prompt=prompt,
        name="risk_supervisor_deep_agent",
    )
