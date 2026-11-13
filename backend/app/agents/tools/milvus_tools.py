"""确定性工具：Milvus 文本块混合检索（供 Milvus 子 Agent 调用）。"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever
from app.agents.tools.schemas import MilvusSearchParams
from app.core.langfuse import traced_tool


@traced_tool("milvus_search_chunks", count_key="chunks")
def milvus_search_chunks(
    settings: Settings,
    params: MilvusSearchParams,
    embedding_client: DashScopeEmbeddingClient,
    retriever: MilvusHybridRetriever,
    reranker: DashScopeRerankClient | None = None,
) -> dict[str, Any]:
    """执行稠密+稀疏混合检索，可选 rerank，支持个例白名单过滤。

    参数说明：
        settings: 项目配置。
        params: 检索参数（question/embedding/case_ids/top_k）。
        embedding_client: 查询向量客户端；params.embedding 为空时自动生成。
        retriever: Milvus 混合检索器。
        reranker: 可选 rerank 客户端；配置开启时对候选重排。
    返回：
        {"chunks": [ChunkEvidence.to_dict()...], "scores": {...}}。
    """
    embedding = params.embedding
    if not embedding:
        embedding = embedding_client.embed_query(params.question)
    top_k = params.top_k
    use_rerank = bool(
        reranker is not None
        and getattr(settings, "rerank_enabled", True)
        and reranker.is_available()
    )
    candidate_top_k = (
        max(top_k, getattr(settings, "rerank_candidate_top_k", 30))
        if use_rerank
        else top_k
    )
    chunks = retriever.search_chunks(
        params.question,
        embedding,
        case_ids=params.case_ids,
        top_k=candidate_top_k,
    )
    if use_rerank and chunks:
        chunks = reranker.rerank(params.question, chunks, top_n=top_k)
    elif chunks:
        chunks = chunks[:top_k]
    scores = {
        chunk.case_id: chunk.score for chunk in chunks if chunk.score is not None
    }
    return {
        "chunks": [chunk.to_dict() for chunk in chunks],
        "scores": scores,
    }
