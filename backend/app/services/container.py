"""运行期服务组合根：集中构造外部客户端、子 Agent 与 Supervisor 主链路。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.services.model_client.chat import DashScopeChatClient
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.query.qa import QuestionAnswerAgent
from app.services.query.retrieval import QueryRetrievalService
from app.services.vector.hybrid import MilvusHybridRetriever


@dataclass(frozen=True)
class ServiceContainer:
    """一次进程生命周期内复用的服务集合。

    参数说明：
        settings: 项目配置。
        chat: 云端聊天客户端。
        retrieval: PostgreSQL + Milvus + 对象存储检索服务。
        qa: 证据约束问答 Agent（确定性快速路径与降级路径）。
        supervisor: Supervisor 主 Agent（运行期问答入口）。
        pg_agent/milvus_agent/object_agent: 三个存储子 Agent。
        deep_agent: Deep Agents harness 可运行实例（可选，懒加载）。
    """

    settings: Settings
    chat: DashScopeChatClient
    retrieval: QueryRetrievalService
    qa: QuestionAnswerAgent
    supervisor: Any
    pg_agent: Any
    milvus_agent: Any
    object_agent: Any
    deep_agent: Any | None = None


def build_container(settings: Settings | None = None) -> ServiceContainer:
    """构造运行期依赖图。

    参数说明：
        settings: 可选配置覆盖，主要用于测试和脚本。
    返回：
        已完成依赖注入的服务容器。
    """
    resolved = settings or Settings.from_env()
    chat = DashScopeChatClient(resolved)
    embedding = DashScopeEmbeddingClient(resolved)
    reranker = DashScopeRerankClient(resolved)
    # MilvusHybridRetriever 内部懒加载并缓存唯一客户端（永不关闭），
    # 避免 pymilvus 按 uri+db 共享连接时“每次创建→close”触发的并发竞态。
    vector = MilvusHybridRetriever(resolved)
    retrieval = QueryRetrievalService(resolved, embedding, vector, reranker=reranker)
    qa = QuestionAnswerAgent(retrieval, chat)

    # 三个存储子 Agent。
    from app.agents.pg_agent import PGAgent
    from app.agents.milvus_agent import MilvusAgent
    from app.agents.object_agent import ObjectAgent
    pg_agent = PGAgent(resolved)
    milvus_agent = MilvusAgent(resolved, embedding, vector, reranker)
    object_agent = ObjectAgent(resolved)

    # Deep Agents 生产级 harness（plan + 子 Agent 委派 + 状态机图）。
    # 构建图本身不发起网络调用，仅在运行时问答用到；配置了模型才创建。
    deep_agent = None
    if resolved.dashscope_api_key:
        from app.agents.harness import build_production_agent
        # 复用进程级客户端/检索器，避免 deep 图内重复建连。
        deep_agent = build_production_agent(
            resolved,
            chat,
            retriever=vector,
            embedding_client=embedding,
            reranker=reranker,
        )

    # Supervisor 主 Agent（运行期入口）。
    from app.agents.supervisor import AgentBudget, SupervisorAgent
    supervisor = SupervisorAgent(
        resolved,
        retrieval,
        qa,
        pg_agent,
        milvus_agent,
        object_agent,
        budget=AgentBudget.from_settings(resolved),
        deep_agent=deep_agent,
        chat=chat,
    )
    return ServiceContainer(
        settings=resolved,
        chat=chat,
        retrieval=retrieval,
        qa=qa,
        supervisor=supervisor,
        pg_agent=pg_agent,
        milvus_agent=milvus_agent,
        object_agent=object_agent,
        deep_agent=deep_agent,
    )
