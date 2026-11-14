"""8 节点单向 StateGraph 拓扑（与旧分支一致，rebuild 版）。

节点顺序：normalize_input → structured_recall → semantic_supplement →
rank_and_select → enrich_cases → extract_case_references →
synthesize_forecast_tips → assemble_result。

说明：LangGraph 1.2.x 对 StateGraph(dict) 采用“节点返回即整包替换”的语义，
会把初始 state 中未被节点返回的键（run_id / request / deadline_monotonic 等）
直接丢掉，导致第 2 个节点读取 state["run_id"] 时 KeyError、整条管线必然失败。
因此这里显式声明 TypedDict state schema（total=False），节点只返回增量字段，
其余键由 LangGraph 自动保留合并。
"""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from ..infrastructure.data_store import PgMilvusDataStore
from ..llm.llm_service import SmartCaseLlmService
from .nodes import SmartCaseGraphNodes


class SmartCaseMatchState(TypedDict, total=False):
    """相似个例匹配 8 节点图的状态键集合。

    字段说明：
        run_id: 本次运行唯一标识（用于进度表与 Langfuse 埋点）。
        client_progress_id: 前端进度 id（可为空串）。
        request: 标准化前的原始请求字典。
        warnings: 累计业务警告。
        node_status: 每个节点的执行状态快照。
        deadline_monotonic: 截止时间（perf_counter 单调时钟），用于 LLM 超时。
        query: normalize_input 产出的标准化查询。
        all_cases: 全量历史个例。
        candidate_cases: 结构化召回候选。
        scored_cases: 融合打分后的候选。
        selected_cases: 质量门槛 + 多样性选择后的入选个例（最多 3 个）。
        enriched_cases: 证据富化后的入选个例。
        case_references: 逐例提炼的参考经验。
        forecast_summary: 跨个例综合研判摘要。
        forecast_tips: 综合预报提示列表。
        final_output: assemble_result 产出的最终对外结果。
    """
    run_id: str
    client_progress_id: str
    request: dict[str, Any]
    warnings: list[str]
    node_status: dict[str, Any]
    deadline_monotonic: float | None
    query: dict[str, Any]
    all_cases: list[dict[str, Any]]
    candidate_cases: list[dict[str, Any]]
    scored_cases: list[dict[str, Any]]
    selected_cases: list[dict[str, Any]]
    enriched_cases: list[dict[str, Any]]
    case_references: list[dict[str, Any]]
    forecast_summary: dict[str, Any]
    forecast_tips: list[dict[str, Any]]
    final_output: dict[str, Any]


def build_smart_case_graph(
    store: PgMilvusDataStore,
    embedding_client: Any,
    rerank_client: Any,
    llm_service: SmartCaseLlmService,
) -> Any:
    """构建并编译相似个例匹配的 8 节点 LangGraph。

    参数说明：
        store: 只读数据源（PgMilvusDataStore）。
        embedding_client: 查询向量客户端。
        rerank_client: 专用重排客户端。
        llm_service: 候选重排/逐例提炼/综合研判服务。
    返回：
        编译后的 StateGraph；调用 graph.invoke(initial_state)。
    """
    nodes = SmartCaseGraphNodes(store, embedding_client, rerank_client, llm_service)
    builder = StateGraph(SmartCaseMatchState)
    builder.add_node("normalize_input", nodes.normalize_input)
    builder.add_node("structured_recall", nodes.structured_recall)
    builder.add_node("semantic_supplement", nodes.semantic_supplement)
    builder.add_node("rank_and_select", nodes.rank_and_select)
    builder.add_node("enrich_cases", nodes.enrich_cases)
    builder.add_node("extract_case_references", nodes.extract_case_references)
    builder.add_node("synthesize_forecast_tips", nodes.synthesize_forecast_tips)
    builder.add_node("assemble_result", nodes.assemble_result)

    builder.set_entry_point("normalize_input")
    builder.add_edge("normalize_input", "structured_recall")
    builder.add_edge("structured_recall", "semantic_supplement")
    builder.add_edge("semantic_supplement", "rank_and_select")
    builder.add_edge("rank_and_select", "enrich_cases")
    builder.add_edge("enrich_cases", "extract_case_references")
    builder.add_edge("extract_case_references", "synthesize_forecast_tips")
    builder.add_edge("synthesize_forecast_tips", "assemble_result")
    builder.add_edge("assemble_result", END)
    return builder.compile()
