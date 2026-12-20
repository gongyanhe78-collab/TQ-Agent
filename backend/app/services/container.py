"""运行期服务组合根：集中构造外部客户端、子 Agent 与 Supervisor 主链路。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings
from app.services.model_client.chat import DashScopeChatClient
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.query.qa import QuestionAnswerAgent
from app.services.query.retrieval import QueryRetrievalService
from app.services.vector.hybrid import MilvusHybridRetriever

LOGGER = logging.getLogger("uvicorn.error")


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
        engine: SQLAlchemy 引擎（账号/会话/记忆事实表）。
        redis_client: Redis 降级封装客户端（会话热存储与写缓冲）。
        auth_service: 本地账号认证服务（访问令牌 + 刷新令牌族）。
        session_store_for: 按 user_id 构造会话仓储的工厂函数。
        session_persistence: 会话写缓冲与异步落库（Redis pending + PG）。
        memory_service_for: 按 user_id 构造长期记忆服务的工厂函数（P4，Redis 画像缓存 + PG 权威 + Milvus 索引）。
        conversation_memory_for: 按 user_id 构造会话内短期记忆管理器的工厂函数（P3）。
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
    ab_router: Any | None = None
    general_agent: Any | None = None
    idempotency_registry: Any | None = None
    engine: Any | None = None
    redis_client: Any | None = None
    auth_service: Any | None = None
    session_store_for: Any | None = None
    session_persistence: Any | None = None
    memory_service_for: Any | None = None
    conversation_memory_for: Any | None = None
    feedback_tasks_for: Any | None = None
    profile_extract_tasks_for: Any | None = None
    audit_repository: Any | None = None
    user_admin_repository: Any | None = None
    rate_limiter: Any | None = None
    cost_guard: Any | None = None
    usage_repository: Any | None = None
    quota_service: Any | None = None
    circuit_breaker: Any | None = None
    content_safety: Any | None = None
    prompt_registry: Any | None = None
    config_service: Any | None = None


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

    # ---- P0 数据层：SQLAlchemy 引擎（阶段7 的 Prompt 版本库依赖它）。 ----
    from app.db.base import create_db_engine
    engine = create_db_engine(resolved)

    # 阶段7：Prompt 版本库（无 DashScope key 也创建，供 admin 管理接口使用）。
    from app.db.prompt_repository import PromptRepository
    from app.services.prompt_registry import PromptRegistry
    prompt_registry = PromptRegistry(
        PromptRepository(engine),
        enabled=resolved.prompt_registry_enabled,
        default_version=resolved.prompt_default_version,
    )
    # 长期画像提取提示词模板（阶段7 可管理/版本化；幂等只写缺失，失败不阻塞启动）。
    try:
        from app.services.profile_extractor import DEFAULT_PROFILE_EXTRACT_PROMPT
        prompt_registry.repository.seed_if_missing(
            [{
                "name": "profile.extract",
                "content": DEFAULT_PROFILE_EXTRACT_PROMPT,
                "params": {"messages": "会话消息文本", "has_profile": "是否含画像信号"},
            }]
        )
    except Exception as exc:  # noqa: BLE001 - 模板种子失败不影响启动
        LOGGER.warning("[画像提取] profile.extract 模板种子失败: %s", exc)

    # Deep Agents 生产级 harness（plan + 子 Agent 委派 + 状态机图）。
    # 构建图本身不发起网络调用，仅在运行时问答用到；配置了模型才创建。
    # 阶段8：动态配置/灰度发布（ConfigService 依赖 engine；关闭总开关时也创建，供 admin 管理）。
    from app.db.config_repository import ConfigRepository
    from app.services.config_service import ConfigService
    config_service = ConfigService(
        ConfigRepository(engine),
        settings=resolved,
        enabled=resolved.dynamic_config_enabled,
    )

    deep_agent = None
    ab_router = None
    if resolved.dashscope_api_key:
        from app.agents.harness import build_production_agent
        from app.agents.harness.deep_agents_runtime import AbDeepAgentRouter
        # 复用进程级客户端/检索器，避免 deep 图内重复建连。
        deep_agent = build_production_agent(
            resolved,
            chat,
            retriever=vector,
            embedding_client=embedding,
            reranker=reranker,
            prompt_resolver=prompt_registry,
        )
        # 阶段7 A/B：按 request_id 分桶路由 A/B 版 Deep Agent；
        # 未启用 A/B 时恒返回 A 版（复用 deep_agent，无额外开销）。
        ab_router = AbDeepAgentRouter(
            agent_a=deep_agent,
            settings=resolved,
            chat_client=chat,
            retriever=vector,
            embedding_client=embedding,
            reranker=reranker,
            prompt_resolver=prompt_registry,
        )
    general_agent = None
    if resolved.dashscope_api_key:
        from app.agents.harness.general_web_agent import build_general_web_agent
        general_agent = build_general_web_agent(resolved, chat)

    # ---- 数据层续：Redis 客户端与按用户隔离的会话仓储。 ----
    from app.db.repositories import AuthRepository
    from app.db.session_repository import SqlAlchemySessionStore
    from app.services.session_persistence import SessionPersistence
    from app.agents.supervisor.memory import ConversationMemoryManager
    from app.storage.redis.client import RedisClient
    redis_client = RedisClient(resolved.redis_url, enabled=True)
    from app.services.query.idempotency import QueryIdempotencyRegistry
    idempotency_registry = QueryIdempotencyRegistry(
        redis_client,
        ttl_seconds=resolved.idempotency_ttl_seconds,
        prefix="risk",
    )
    def session_store_for(user_id: str) -> SqlAlchemySessionStore:
        """按用户构造会话存储。"""
        return SqlAlchemySessionStore(engine, str(user_id))
    session_persistence = SessionPersistence(
        session_store_for,
        redis_client,
        flush_idle_seconds=resolved.memory_flush_idle_seconds,
        flush_batch_size=resolved.memory_flush_batch_size,
    )

    # ---- P4 长期记忆：Redis 画像缓存 + PG 权威 + Milvus 可重建索引。 ----
    from app.db.memory_repository import MemoryRepository
    from app.services.memory_service import MemoryService
    from app.services.vector.milvus_memory_store import MilvusMemoryStore
    milvus_memory_store = MilvusMemoryStore(resolved)
    def memory_service_for(user_id: str) -> MemoryService:
        """按用户构造长期记忆服务。"""
        return MemoryService(
            repository=MemoryRepository(engine),
            vector_store=milvus_memory_store,
            redis_client=redis_client,
            embedding_client=embedding,
            profile_ttl_seconds=resolved.memory_profile_ttl_seconds,
        )

    # ---- 长期画像 LLM 结构化提取：切会话/空闲定时/兜底扫描触发（异步，不阻塞主链路）。 ----
    profile_extract_tasks_for = None
    if resolved.dashscope_api_key:
        from app.services.profile_extract_tasks import ProfileExtractionTaskService
        from app.services.profile_extractor import ProfileExtractor
        profile_extractor = ProfileExtractor(
            chat,
            prompt_registry=prompt_registry,
            settings=resolved,
        )
        profile_extract_tasks = ProfileExtractionTaskService(
            repository=MemoryRepository(engine),
            extractor=profile_extractor,
            session_store_for=session_store_for,
            memory_service_for=memory_service_for,
            settings=resolved,
        )

        def profile_extract_tasks_for(uid: str | None = None) -> ProfileExtractionTaskService:
            """返回进程级画像提取任务服务单例（可空 uid，语义与反馈任务一致）。"""
            return profile_extract_tasks

    # ---- P3 短期记忆：按 user_id 构造会话内记忆管理器（Redis 热 + PG 权威）。 ----
    def conversation_memory_for(user_id: str) -> ConversationMemoryManager:
        """按用户构造会话内短期记忆管理器。"""
        return ConversationMemoryManager(
            session_store_for(user_id),
            redis_client=redis_client,
            token_budget=resolved.memory_token_budget,
            reserve_ratio=resolved.memory_reserve_ratio,
            recent_turn_limit=resolved.memory_recent_turn_limit,
        )

    # ---- P1 认证：访问令牌 + 刷新令牌族（本地账号，密码只存 argon2id 哈希）。 ----
    from app.security.tokens import AccessTokenService
    from app.services.auth_service import AuthService
    auth_service = AuthService(
        repository=AuthRepository(engine),
        access_tokens=AccessTokenService(
            secret=resolved.auth_jwt_secret,
            ttl_seconds=resolved.auth_access_ttl_seconds,
        ),
    )

    # ---- 阶段5：限流 / 成本配额 / 熔断降级 ----
    from app.security.circuit_breaker import CircuitBreaker
    from app.security.ratelimit import RateLimiter
    from app.services.query.cost_guard import CostGuard
    rate_limiter = RateLimiter(
        redis_client,
        limit_per_minute=resolved.rate_limit_per_minute,
    )
    cost_guard = CostGuard(
        redis_client,
        daily_quota=resolved.token_quota_daily_per_user,
        over_limit_action=resolved.cost_over_limit_action,
    )
    # T08：成本与配额可观测——用量明细落库与配额聚合服务。
    from app.services.cost.usage_repository import UsageRepository
    from app.services.cost.quota_service import QuotaService
    usage_repository = UsageRepository(engine)
    quota_service = QuotaService(cost_guard, repository=usage_repository)
    circuit_breaker = CircuitBreaker(
        fail_threshold=resolved.circuit_breaker_fail_threshold,
        open_seconds=resolved.circuit_breaker_open_seconds,
        half_open_max=resolved.circuit_breaker_half_open_max,
    )
    # 阶段5：把熔断器注入聊天客户端。模型调用失败（无论是否被 Supervisor
    # 降级链吞掉）都在客户端层累计连续失败，SSE 主路径熔断才能真正触发。
    chat.breaker = circuit_breaker

    # ---- 阶段6：内容安全（输入拦截 / 输出打码） ----
    from app.security.content_safety import ContentSafety
    content_safety = ContentSafety(
        enabled=resolved.content_safety_enabled,
        action=resolved.content_safety_action,
    )

    # ---- 阶段4：审计日志与用户管理（RBAC 管理员接口） ----
    from app.db.audit_repository import AuditRepository, UserAdminRepository
    audit_repository = AuditRepository(engine)
    user_admin_repository = UserAdminRepository(engine)

    # ---- P5 会话反馈引导：异步归一化"需要改进"反馈为低权限回答要求。 ----
    feedback_tasks_for = None
    if resolved.dashscope_api_key:
        from app.services.feedback.tasks import FeedbackTaskService
        # 反馈任务服务是进程级单例：后台任务统一托管，关闭时统一取消。
        feedback_tasks = FeedbackTaskService(
            store_for=session_store_for,
            llm_client=chat,
        )
        def feedback_tasks_for(uid: str) -> FeedbackTaskService:
            """返回进程级反馈任务单例。"""
            return feedback_tasks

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
        ab_router=ab_router,
        chat=chat,
        session_persistence=session_persistence,
        conversation_memory=conversation_memory_for,
        memory_service=memory_service_for,
        general_agent=general_agent,
        idempotency_registry=idempotency_registry,
    )
    return ServiceContainer(
        settings=resolved,
        config_service=config_service,
        chat=chat,
        retrieval=retrieval,
        qa=qa,
        supervisor=supervisor,
        pg_agent=pg_agent,
        milvus_agent=milvus_agent,
        object_agent=object_agent,
        deep_agent=deep_agent,
        ab_router=ab_router,
        general_agent=general_agent,
        idempotency_registry=idempotency_registry,
        engine=engine,
        redis_client=redis_client,
        auth_service=auth_service,
        session_store_for=session_store_for,
        session_persistence=session_persistence,
        memory_service_for=memory_service_for,
        conversation_memory_for=conversation_memory_for,
        feedback_tasks_for=feedback_tasks_for,
        profile_extract_tasks_for=profile_extract_tasks_for,
        audit_repository=audit_repository,
        user_admin_repository=user_admin_repository,
        rate_limiter=rate_limiter,
        cost_guard=cost_guard,
        usage_repository=usage_repository,
        quota_service=quota_service,
        circuit_breaker=circuit_breaker,
        content_safety=content_safety,
        prompt_registry=prompt_registry,
    )
