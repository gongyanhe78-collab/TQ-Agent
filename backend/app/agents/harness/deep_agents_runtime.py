"""Deep Agents harness 适配：注册项目确定性工具并创建可运行 deep agent。

选型方案 B（Deep Agents，PyPI deepagents）。本模块为 PoC 级适配：
把 pg_find_cases / milvus_search_chunks / object_lookup_images 包装为
langchain tools，用 DashScopeChatModel 作为模型后端。
"""

from __future__ import annotations

import threading
from typing import Any

from langchain_core.tools import tool

from app.agents.harness.dashscope_chat_model import DashScopeChatModel
from app.agents.tools.schemas import (
    MilvusSearchParams,
    ObjectLookupParams,
    PgCountParams,
    PgSearchParams,
    TOOL_DESCRIPTIONS,
)
from app.core.config import Settings
from app.agents.smart_case_match.agent import SmartCaseMatchAgent
from app.agents.harness.progress_bridge import get_progress_sink
from app.agents.harness.repeat_guard import RepeatCallGuardMiddleware
from app.agents.harness.delegation_tail_guard import DelegationTailGuardMiddleware
from app.agents.smart_case_match.agent_card import SMART_CASE_MATCH_AGENT_CARD
from app.agents.smart_case_match.infrastructure.data_store import PgMilvusDataStore
from app.agents.smart_case_match.schemas import SmartCaseMatchRequest, SmartCaseMatchStructuredReply
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever

# 运行期子 Agent 工具白名单：只读，绝不含写操作。
ALLOWED_TOOL_NAMES: frozenset[str] = frozenset(
    {"pg_find_cases", "pg_count_cases", "milvus_search_chunks", "object_lookup_images", "smart_case_match_search"}
)


# 相似个例结果缓存复用进程级共享 Redis 客户端：工具每次调用都新建连接会泄漏连接池。
_scm_redis_client: Any | None = None


def _shared_scm_redis(settings: Settings) -> Any:
    """返回进程级共享的相似个例缓存 RedisClient（懒初始化，失败静默降级）。

    参数说明：
        settings: 项目配置。
    返回：
        RedisClient 实例；未启用缓存时返回 disabled 客户端。
    """
    global _scm_redis_client
    if _scm_redis_client is None:
        from app.storage.redis.client import RedisClient

        _scm_redis_client = RedisClient(
            settings.redis_url,
            enabled=bool(getattr(settings, "smart_case_match_cache_enabled", True)),
        )
    return _scm_redis_client


# P1：喂给相似个例子 Agent 的匹配结果精简字段白名单。
# 只保留前端三段式展示与主 Agent 分析所需的结构字段；图片 URL、维度诊断等
# 大字段在工具返回层裁掉，从根上缩小子 Agent（model#4）与主 Agent（model#7）
# 的输入上下文。页面直接调用 /api/smart-case-match 与 Redis 缓存仍走完整结果。
_SCM_AGENT_CASE_KEEP_FIELDS: frozenset[str] = frozenset({
    "case_id", "rank", "title", "date_range", "disaster_types",
    "affected_areas", "source_pdf", "retrieval_score", "score_breakdown",
    "match_reasons", "key_references", "key_differences", "similarities",
    "reference_source", "reference_status",
})


def _trim_scm_result_for_agent(result: dict[str, Any]) -> dict[str, Any]:
    """把 smart_case_match_search 的完整结果精简成喂给 Agent 的视图（P1）。

    参数说明：
        result: SmartCaseMatchResponse.model_dump() 的完整结果字典。
    返回：
        精简后的结果字典：matched_cases 每个个例只保留展示字段，
        图片 URL 与维度诊断等大字段被裁掉；顶层结构化字段原样保留。
    """
    trimmed = dict(result)
    cases = list(result.get("matched_cases") or [])
    keep = []
    for case in cases:
        if not isinstance(case, dict):
            continue
        keep.append({key: case[key] for key in _SCM_AGENT_CASE_KEEP_FIELDS if key in case})
    trimmed["matched_cases"] = keep
    return trimmed


def build_runtime_tools(
    settings: Settings,
    embedding_client: DashScopeEmbeddingClient | None = None,
    retriever: MilvusHybridRetriever | None = None,
    reranker: DashScopeRerankClient | None = None,
) -> list[Any]:
    """把确定性存储工具注册为 langchain tools（绑定 settings 依赖）。

    参数说明：
        settings: 项目配置。
        embedding_client: 查询向量客户端。
        retriever: Milvus 混合检索器。
        reranker: 可选 rerank 客户端。
    返回：
        langchain tools 列表（@tool 装饰的函数）。
    """
    from app.agents.tools.pg_tools import pg_find_cases as pg_find_cases_impl
    from app.agents.tools.pg_tools import pg_count_cases as pg_count_cases_impl
    from app.agents.tools.object_tools import object_lookup_images as object_lookup_impl
    from app.agents.tools.milvus_tools import milvus_search_chunks as milvus_search_impl

    embedding_client = embedding_client or DashScopeEmbeddingClient(settings)
    retriever = retriever or MilvusHybridRetriever(settings)
    reranker = reranker or (DashScopeRerankClient(settings) if settings.dashscope_rerank_model else None)

    @tool(args_schema=PgSearchParams)
    def pg_find_cases(
        disasters: list[str] | None = None,
        regions: list[str] | None = None,
        year: int | None = None,
        start_date: Any | None = None,
        end_date: Any | None = None,
        metrics: list[str] | None = None,
        case_ids: list[str] | None = None,
        limit: int = 30,
    ) -> dict[str, Any]:
        """按灾种/区域/年份/日期/指标过滤 PostgreSQL 个例表并装载权威事实。"""
        params = PgSearchParams(
            disasters=disasters or [],
            regions=regions or [],
            year=year,
            start_date=start_date,
            end_date=end_date,
            metrics=metrics or [],
            case_ids=case_ids,
            limit=limit,
        )
        return pg_find_cases_impl(settings, params)

    @tool(args_schema=PgCountParams)
    def pg_count_cases(
        disasters: list[str] | None = None,
        regions: list[str] | None = None,
        year: int | None = None,
        start_date: Any | None = None,
        end_date: Any | None = None,
        metrics: list[str] | None = None,
        group_by: list[str] | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        """按灾种/区域/年份/日期/指标统计 PostgreSQL 个例数量并分组（COUNT/GROUP BY）。"""
        params = PgCountParams(
            disasters=disasters or [],
            regions=regions or [],
            year=year,
            start_date=start_date,
            end_date=end_date,
            metrics=metrics or [],
            group_by=group_by or [],
            limit=limit,
        )
        return pg_count_cases_impl(settings, params)

    @tool(args_schema=MilvusSearchParams)
    def milvus_search_chunks(
        question: str,
        embedding: list[float] | None = None,
        case_ids: list[str] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """文本块稠密+稀疏混合检索（RRF + rerank），支持个例白名单。"""
        params = MilvusSearchParams(
            question=question,
            embedding=embedding or [],
            case_ids=case_ids,
            top_k=top_k,
        )
        return milvus_search_impl(
            settings, params, embedding_client, retriever, reranker
        )

    @tool(args_schema=ObjectLookupParams)
    def object_lookup_images(
        case_ids: list[str],
        disasters: list[str] | None = None,
        max_images: int = 8,
    ) -> dict[str, Any]:
        """按个例与灾种读取图件元数据并生成短期访问 URL。"""
        params = ObjectLookupParams(
            case_ids=case_ids,
            disasters=disasters or [],
            max_images=max_images,
        )
        return object_lookup_impl(settings, params)

    @tool(args_schema=SmartCaseMatchRequest)
    def smart_case_match_search(
        process_name: str = "",
        start_date: str = "",
        end_date: str = "",
        date: str = "",
        disaster_types: list[str] | None = None,
        affected_areas: list[str] | None = None,
        observation_description: str = "",
        circulation_description: str = "",
        intensity_description: str = "",
        metric_descriptions: dict | None = None,
        raw_query: str = "",
        progress_id: str = "",
        diversity_mode: str = "moderate",
        include_images: bool = True,
        previous_results: dict | None = None,
        follow_up: str = "",
    ) -> dict[str, Any]:
        """按新灾害过程匹配历史相似个例（固定返回 top3），可携带 previous_results/follow_up 追问。"""
        request = SmartCaseMatchRequest(
            process_name=process_name,
            start_date=start_date,
            end_date=end_date,
            date=date,
            disaster_types=disaster_types or [],
            affected_areas=affected_areas or [],
            observation_description=observation_description,
            circulation_description=circulation_description,
            intensity_description=intensity_description,
            metric_descriptions=metric_descriptions or {},
            raw_query=raw_query,
            progress_id=progress_id,
            diversity_mode=diversity_mode,
            include_images=include_images,
            previous_results=previous_results,
            follow_up=follow_up,
        )
        store = PgMilvusDataStore(settings, retriever, embedding_client)
        agent = SmartCaseMatchAgent(
            settings,
            store=store,
            embedding_client=embedding_client,
            rerank_client=reranker,
            redis_client=_shared_scm_redis(settings),
        )
        # 进度桥接：读取当前上下文的进度回调（supervisor 图调用时注入），
        # 透传给 8 节点图，让节点级进度实时推到 SSE；非流式/无回调时静默。
        result = agent.run(request, on_progress=get_progress_sink()).model_dump()
        # P1：工具返回层精简喂给子 Agent 的匹配明细（裁掉图片/维度诊断大字段），
        # 缩小子 Agent 生成回复（model#4）与主 Agent 最终回答（model#7）的输入上下文；
        # 结构化展示字段（title/date/相似度/理由/参考经验/关键差异）全部保留。
        return _trim_scm_result_for_agent(result)

    pg_find_cases.description = TOOL_DESCRIPTIONS["pg_find_cases"]
    pg_count_cases.description = TOOL_DESCRIPTIONS["pg_count_cases"]
    milvus_search_chunks.description = TOOL_DESCRIPTIONS["milvus_search_chunks"]
    object_lookup_images.description = TOOL_DESCRIPTIONS["object_lookup_images"]
    smart_case_match_search.description = SMART_CASE_MATCH_AGENT_CARD.description
    return [pg_find_cases, pg_count_cases, milvus_search_chunks, object_lookup_images, smart_case_match_search]


def build_subagent_specs(
    settings: Settings,
    tools: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """构建 3 个存储子 Agent 的声明式规格（isolated 隔离 + 工具白名单）。

    参数说明：
        settings: 项目配置。
        tools: langchain tools；为空时自动注册白名单工具。
    返回：
        deepagents SubAgent TypedDict 列表：pg_agent / milvus_agent / object_agent。
        每个子 Agent 只暴露自己的只读工具，防止越权检索/取图。
    """
    runtime_tools = tools if tools is not None else build_runtime_tools(settings)
    by_name = {tool.name: tool for tool in runtime_tools}
    return [
        {
            "name": "pg_agent",
            "description": (
                "PostgreSQL 结构化检索与计数子 Agent：负责按灾种/区域/年份/日期/指标"
                "条件检索个例（pg_find_cases）或统计次数（pg_count_cases，返回 total 与分组）。"
                "不检索原文、不取图件。"
            ),
            "system_prompt": (
                "你是 PostgreSQL 结构化检索与计数子 Agent。"
                "只能使用 pg_find_cases 检索个例、pg_count_cases 统计次数。"
                "计数必须直接引用 pg_count_cases 返回的 total 与 groups，不要自行估算。"
                "未提及灾种/区域/指标时对应参数传空（空列表表示不限制），不要自行枚举。"
                "pg_count_cases 返回 window_total / suggested_missing_disasters 时，"
                "先核对 total 与 window_total，漏了灾种就补全后再统计。"
            ),
            "tools": [by_name["pg_find_cases"], by_name["pg_count_cases"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=2, agent_label="pg_agent")],
            "mode": "isolated",
        },
        {
            "name": "milvus_agent",
            "description": (
                "Milvus 原文混合检索子 Agent：负责按问题语义检索 PDF 原文文本块"
                "（稠密+稀疏混合 + RRF + rerank），可接收 case_ids 白名单缩小范围。"
                "不做统计、不取图件。"
            ),
            "system_prompt": (
                "你是 Milvus 原文检索子 Agent。只能使用 milvus_search_chunks 检索文本块。"
                "若上下文给了 case_ids 白名单，务必传给 milvus_search_chunks 以缩小范围。"
                "收敛规则：同一工具同一参数禁止重复调用；每次调用前先说明本次与上次有何不同"
                "（新关键词/新 case_ids/上次缺什么），否则视为无效调用；"
                "检索结果已足够支撑回答时立即停止调用并给出结论，最多检索 3 次。"
            ),
            "tools": [by_name["milvus_search_chunks"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=4, agent_label="milvus_agent", stop_when_useful=True)],
            "mode": "isolated",
        },
        {
            "name": "smart_case_match_agent",
            "description": SMART_CASE_MATCH_AGENT_CARD.description,
            "system_prompt": (
                "你是相似个例匹配子 Agent。只能使用 smart_case_match_search 工具。"
                "任务明确要求执行相似个例匹配时，第一轮就直接调用 smart_case_match_search"
                "（一次调用即可拿到完整结果），不要先输出解释文字、不要询问、不要复述任务。"
                "触发场景：用户给出一个【当前/新发生的灾害过程】（实况/环流/强度描述，"
                "可能不在知识库时间范围内）并要求分析、预警、预报或历史参考时调用；"
                "如“实况+帮我分析一下并作出预警”“像历史上哪次”“有没有类似过程”。"
                "统计/计数类问题（如“几次/多少”）不调用。"
                "多轮追问时：条件变化（新的灾种/区域/日期）就带上新条件重新调用；"
                "只问“为什么选第几个/解释一下”时携带 previous_results 与 follow_up，"
                "不重跑全管线。同一参数禁止重复调用。"
                "【结构化输出要求】调用 smart_case_match_search 拿到 JSON 结果后，"
                "在最终回答中按响应格式输出：report 字段只写【一句话中文结论】"
                "（≤100 字，直接概述匹配结论与最高风险点），禁止展开、禁止逐条重写"
                "Top3 明细（标题/日期/相似度/理由/参考经验/关键差异全部由 matched_cases"
                "结构化字段承载）；matched_cases / forecast_summary / forecast_tips /"
                "warnings 四个字段必须从工具返回的 JSON 中【原样拷贝】，禁止改写、"
                "遗漏或自行编造。"
            ),
            "tools": [by_name["smart_case_match_search"]],
            "response_format": SmartCaseMatchStructuredReply,
            "middleware": [RepeatCallGuardMiddleware(max_rounds=2, agent_label="smart_case_match_agent")],
            "mode": "isolated",
        },
        {
            "name": "object_agent",
            "description": (
                "图件装配子 Agent：负责按个例与灾种读取图件元数据并生成访问 URL"
                "（object_lookup_images）。不做检索与计数。"
            ),
            "system_prompt": (
                "你是图件装配子 Agent。只能使用 object_lookup_images 读取图件。"
                "按给定 case_ids 与灾种返回图件清单与访问 URL。"
                "收敛规则：一次调用即可覆盖全部 case_ids；不要对同一 case_ids 重复调用；"
                "结果已取得时立即给出清单与访问 URL。"
            ),
            "tools": [by_name["object_lookup_images"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=3, agent_label="object_agent")],
            "mode": "isolated",
        },
    ]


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


class AbDeepAgentRouter:
    """按 request_id 分桶路由 A/B 版 Deep Agent（阶段7 A/B 运行时接入）。

    参数说明：
        agent_a: 容器启动时已构建的 A 版 agent（复用进程级单例，避免重复构建）。
        settings: 项目配置。
        chat_client: DashScopeChatClient。
        retriever/embedding_client/reranker: 进程级共享客户端。
        prompt_resolver: PromptRegistry，用于解析 A/B 版本与分桶。
        ab_name: 参与 A/B 的模板名（默认 supervisor.main）。
    说明：
        A 版直接复用传入的 agent_a（未启用 A/B 或未分到 B 桶时恒走 A）；
        B 版首次被分到 B 桶时懒构建并按 (ab_name, b_version) 缓存，
        避免 A/B 未启用时的额外开销；构建图本身无网络调用。
    """

    def __init__(
        self,
        *,
        agent_a: Any,
        settings: Settings,
        chat_client: Any,
        retriever: MilvusHybridRetriever | None = None,
        embedding_client: DashScopeEmbeddingClient | None = None,
        reranker: DashScopeRerankClient | None = None,
        prompt_resolver: Any | None = None,
        ab_name: str = "supervisor.main",
    ) -> None:
        """初始化 A/B 路由。

        参数说明：
            agent_a: A 版 agent 实例（进程级单例）。
            settings: 项目配置。
            chat_client: DashScopeChatClient。
            retriever/embedding_client/reranker: 进程级共享客户端。
            prompt_resolver: PromptRegistry。
            ab_name: 参与 A/B 的模板名。
        """
        self._agent_a = agent_a
        self._settings = settings
        self._chat_client = chat_client
        self._retriever = retriever
        self._embedding_client = embedding_client
        self._reranker = reranker
        self._prompt_resolver = prompt_resolver
        self._ab_name = ab_name
        self._agent_b_cache: dict[tuple[str, int], Any] = {}
        self._lock = threading.Lock()

    def get_agent(self, request_id: str) -> tuple[str, Any]:
        """按 request_id 分桶返回 (桶, agent)。

        参数说明：
            request_id: 请求贯穿 ID（稳定分桶键）。
        返回：
            ("A", A版agent) 或 ("B", B版agent)；未启用 A/B、分桶为 A、
            或 B 版缺失时恒返回 ("A", A版agent)。
        """
        template = None
        if self._prompt_resolver is not None:
            try:
                template = self._prompt_resolver.get_prompt_ab(self._ab_name, request_id)
            except Exception:  # noqa: BLE001 - 版本库异常回退 A 版
                template = None
        if template is None or template.get("ab_bucket") != "B":
            return "A", self._agent_a
        b_version = int(template.get("version") or 0)
        key = (self._ab_name, b_version)
        with self._lock:
            agent = self._agent_b_cache.get(key)
            if agent is None:
                agent = build_production_agent(
                    self._settings,
                    self._chat_client,
                    retriever=self._retriever,
                    embedding_client=self._embedding_client,
                    reranker=self._reranker,
                    system_prompt=str(template.get("content") or ""),
                )
                self._agent_b_cache[key] = agent
            return "B", agent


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


