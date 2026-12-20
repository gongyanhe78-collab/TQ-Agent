"""Deep Agents harness 运行期工具注册与相似个例结果精简。"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from app.agents.harness.progress_bridge import get_progress_sink
from app.agents.smart_case_match.agent import SmartCaseMatchAgent
from app.agents.smart_case_match.infrastructure.data_store import PgMilvusDataStore
from app.agents.smart_case_match.schemas import (
    SMART_CASE_MATCH_DESCRIPTION,
    SmartCaseMatchRequest,
)
from app.agents.tools.schemas import (
    MilvusSearchParams,
    ObjectLookupParams,
    PgCountParams,
    PgSearchParams,
    TOOL_DESCRIPTIONS,
)
from app.core.config import Settings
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
    smart_case_match_search.description = SMART_CASE_MATCH_DESCRIPTION
    return [pg_find_cases, pg_count_cases, milvus_search_chunks, object_lookup_images, smart_case_match_search]
