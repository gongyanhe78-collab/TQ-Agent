"""Milvus 子 Agent：内部 ReAct（≤2 轮）执行文本混合检索与查询重写。"""

from __future__ import annotations

import time
from typing import Any, Callable

from app.core.config import Settings
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever
from app.agents.protocol import ResultMessage, SubAgentStatus, TaskMessage
from app.agents.tools.schemas import MilvusSearchParams
from app.agents.milvus_agent.strategies import rewrite_query_text


class MilvusAgent:
    """Milvus 文本混合检索子 Agent（策略型，内部 ReAct ≤2 轮）。

    参数说明：
        settings: 项目配置。
        embedding_client: 查询向量客户端。
        retriever: Milvus 混合检索器。
        reranker: 可选 rerank 客户端。
        chunk_searcher: milvus_search_chunks 确定性工具；可注入便于测试。
    """

    def __init__(
        self,
        settings: Settings,
        embedding_client: DashScopeEmbeddingClient,
        retriever: MilvusHybridRetriever,
        reranker: DashScopeRerankClient | None = None,
        chunk_searcher: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_client = embedding_client
        self.retriever = retriever
        self.reranker = reranker
        self.chunk_searcher = chunk_searcher or _default_search

    def run(self, task: TaskMessage) -> ResultMessage:
        """执行一次文本混合检索任务（最多两轮）。

        参数说明：
            task: A2A 任务消息，context 需含 question 与可选 embedding/case_ids/top_k。
        返回：
            ResultMessage；命中原文即 completed，否则 insufficient。
        """
        started = time.monotonic()
        context = task.context
        question = str(context.get("question") or task.instruction)
        embedding = list(context.get("embedding") or [])
        case_ids = context.get("case_ids")
        top_k = int(context.get("top_k") or 10)
        tool_calls = 0
        try:
            result = self._search(question, embedding, case_ids, top_k)
            tool_calls += 1
            if result.get("chunks"):
                return self._completed(task, result, started, tool_calls)
            # 第二轮：改写查询文本后重试。
            rewritten = rewrite_query_text(question, result)
            if rewritten:
                result2 = self._search(rewritten, embedding, case_ids, top_k)
                tool_calls += 1
                if result2.get("chunks"):
                    return self._completed(task, result2, started, tool_calls)
            return ResultMessage(
                task_id=task.task_id,
                agent_id="milvus_agent",
                status=SubAgentStatus.INSUFFICIENT,
                evidence={"chunks": [], "scores": {}},
                reflection="文本块检索未命中相关原文，无法提供原文细节",
                warnings=[],
                stats={"model_calls": 0, "tool_calls": tool_calls,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )
        except Exception as exc:
            return ResultMessage(
                task_id=task.task_id,
                agent_id="milvus_agent",
                status=SubAgentStatus.FAILED,
                reflection=f"Milvus 检索失败：{type(exc).__name__}: {exc}",
                warnings=[f"milvus_agent 异常：{exc}"],
                stats={"model_calls": 0, "tool_calls": tool_calls,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )

    def _search(
        self,
        question: str,
        embedding: list[float],
        case_ids: list[str] | None,
        top_k: int,
    ) -> dict[str, Any]:
        """调用确定性工具执行混合检索。"""
        params = MilvusSearchParams(
            question=question,
            embedding=embedding,
            case_ids=case_ids,
            top_k=top_k,
        )
        return self.chunk_searcher(
            self.settings,
            params,
            self.embedding_client,
            self.retriever,
            self.reranker,
        )

    def _completed(
        self,
        task: TaskMessage,
        result: dict[str, Any],
        started: float,
        tool_calls: int,
    ) -> ResultMessage:
        """构造命中原文的完成结果消息。"""
        return ResultMessage(
            task_id=task.task_id,
            agent_id="milvus_agent",
            status=SubAgentStatus.COMPLETED,
            evidence={"chunks": result.get("chunks") or [],
                      "scores": result.get("scores") or {}},
            reflection="文本块命中相关原文，可提供站点/成因/环流细节",
            warnings=[],
            stats={"model_calls": 0, "tool_calls": tool_calls,
                   "elapsed_ms": int((time.monotonic() - started) * 1000)},
        )


def _default_search(
    settings: Settings,
    params: MilvusSearchParams,
    embedding_client: DashScopeEmbeddingClient,
    retriever: MilvusHybridRetriever,
    reranker: DashScopeRerankClient | None,
) -> dict[str, Any]:
    """默认 milvus_search_chunks 实现，延迟导入避免循环依赖。"""
    from app.agents.tools.milvus_tools import milvus_search_chunks
    return milvus_search_chunks(
        settings, params, embedding_client, retriever, reranker
    )
