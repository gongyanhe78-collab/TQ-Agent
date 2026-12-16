"""项目配置：从环境变量与 .env 读取存储连接信息。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _env_value(name: str, default: str) -> str:
    """读取环境变量，空值按未配置处理。"""
    return os.getenv(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    """读取整数环境变量，非法值回退默认值。"""
    try:
        return int(_env_value(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """读取浮点环境变量，非法值回退默认值。"""
    try:
        return float(_env_value(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    """读取布尔环境变量，支持 true/false、1/0、yes/no。"""
    value = _env_value(name, "true" if default else "false").lower()
    return value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """项目全局配置。

    参数说明：
        project_root: 项目根目录。
        resource_dir: PDF 原始资料目录。
        postgres_host/postgres_port/postgres_user/postgres_password/postgres_db:
            PostgreSQL 连接参数。
        database_url: SQLAlchemy 迁移使用的数据库连接串。
        milvus_uri/milvus_token/milvus_database: Milvus 连接参数。
        milvus_dense_dim: 稠密向量维度，需与嵌入模型一致。
        milvus_dense_top_k/milvus_sparse_top_k/milvus_rrf_k: 混合检索参数。
        milvus_timeout_seconds: Milvus 客户端超时秒数。
        object_endpoint/object_access_key/object_secret_key/object_secure:
            S3 兼容对象存储连接参数（本地 SeaweedFS，生产 MinIO/云 OSS）。
        object_public_endpoint/object_public_secure: 浏览器访问预签名 URL 使用的公开端点。
        object_presign_expiry_seconds: 图件预签名 URL 有效期。
        object_bucket_images/object_bucket_snapshots/object_bucket_artifacts:
            三类对象存储 bucket 名称。
        dashscope_api_key/dashscope_base_url: DashScope OpenAI 兼容接口配置。
        dashscope_chat_model/dashscope_embedding_model: 对话与向量模型名称。
        dashscope_supervisor_model: Deep 主 Agent（Supervisor）使用的模型名
            （子 Agent 仍用 dashscope_chat_model，主 Agent 用更强的模型做意图识别与规划）。
        dashscope_rerank_model/dashscope_rerank_endpoint: 重排序模型与独立原子端点。
        rerank_enabled/rerank_candidate_top_k/rerank_timeout_seconds:
            是否启用重排序、送入重排序的候选数和请求超时。
        model_connect_timeout_seconds/model_read_timeout_seconds: 外部模型超时。
        web_search_enabled/web_search_forced/rag_empty_upgrade_web_search:
            开放域联网搜索：与本地知识库无关的问题直接调用模型联网搜索回答；
            rag_empty_upgrade_web_search 表示知识库检索为空时自动升级联网搜索。
        embedding_batch_size: 单次向量请求的文本条数。
        agent_max_seconds/agent_max_steps/agent_max_model_calls/
            agent_step_timeout_seconds: Supervisor 主 Agent 的请求预算
            （截止秒数 / 循环轮数 / 模型调用上限 / 单步超时）。
        langfuse_public_key/langfuse_secret_key/langfuse_host/langfuse_enabled:
            Langfuse 可观测性配置；同时有 public/secret key 时启用埋点。
        langfuse_a_route_enabled: Langfuse 开启时是否启用 A 路线
            （LangChain callback 自动展开 Deep Agents 图内部 span）。
        prometheus_url/alertmanager_url: 管理员总览指标摘要使用的监控服务地址（容器内网）。
        dynamic_config_enabled: 动态配置/灰度发布总开关（阶段8，默认关，灰度上线后开）。
        memory_extract_enabled: 长期画像 LLM 结构化提取总开关（默认开）。
        memory_extract_model: 提取专用模型，空=复用 dashscope_chat_model。
        memory_extract_timeout_seconds: 提取模型调用超时（秒）。
        memory_extract_min_confidence: 置信度阈值，低于阈值转 candidate/丢弃。
        memory_extract_default_status: 提取成功默认状态（active/candidate）。
        memory_extract_low_confidence: 低置信度策略（keep=写 candidate/discard=丢弃）。
        memory_extract_idle_seconds: 前端空闲定时触发延迟（秒）。
        memory_extract_sweep_interval_seconds: 后端兜底扫描间隔（秒）。
        memory_extract_batch_limit: 单次兜底扫描的会话数上限。
        memory_extract_fallback_rule: 提取失败时是否回退规则提取（默认关）。
        eval_git_commit/eval_dataset/eval_report_dir/eval_record_db: 评测容器化配置
            （评测代码版本、数据集路径、报告目录、是否写库 eval_runs）。
    """

    project_root: Path
    resource_dir: Path
    postgres_host: str
    postgres_port: int
    postgres_user: str
    postgres_password: str
    postgres_db: str
    database_url: str
    milvus_uri: str
    milvus_token: str
    milvus_database: str
    milvus_dense_dim: int
    milvus_dense_top_k: int
    milvus_sparse_top_k: int
    milvus_rrf_k: int
    milvus_timeout_seconds: float
    object_endpoint: str
    object_access_key: str
    object_secret_key: str
    object_secure: bool
    object_region: str
    object_public_endpoint: str
    object_public_secure: bool
    object_presign_expiry_seconds: int
    object_bucket_images: str
    object_bucket_snapshots: str
    object_bucket_artifacts: str
    dashscope_api_key: str
    dashscope_base_url: str
    dashscope_chat_model: str
    dashscope_supervisor_model: str
    dashscope_embedding_model: str
    dashscope_rerank_model: str
    dashscope_rerank_endpoint: str
    rerank_enabled: bool
    rerank_candidate_top_k: int
    rerank_timeout_seconds: float
    model_connect_timeout_seconds: float
    model_read_timeout_seconds: float
    web_search_enabled: bool
    web_search_forced: bool
    rag_empty_upgrade_web_search: bool
    embedding_batch_size: int
    agent_max_seconds: float
    agent_max_steps: int
    agent_max_model_calls: int
    agent_step_timeout_seconds: float
    smart_case_match_deadline_seconds: float
    smart_case_match_cache_enabled: bool
    smart_case_match_cache_ttl_seconds: int
    langfuse_public_key: str
    langfuse_secret_key: str
    langfuse_host: str
    langfuse_enabled: bool
    langfuse_a_route_enabled: bool
    auth_enabled: bool
    auth_jwt_secret: str
    auth_access_ttl_seconds: int
    auth_refresh_ttl_days: int
    auth_refresh_cookie_name: str
    share_ttl_days: int
    report_output_dir: Path
    auth_cookie_secure: bool
    auth_cookie_samesite: str
    redis_url: str
    idempotency_ttl_seconds: int
    memory_flush_idle_seconds: int
    memory_flush_batch_size: int
    memory_token_budget: int
    memory_reserve_ratio: float
    memory_recent_turn_limit: int
    memory_profile_ttl_seconds: int
    memory_extract_enabled: bool
    memory_extract_model: str
    memory_extract_timeout_seconds: int
    memory_extract_min_confidence: float
    memory_extract_default_status: str
    memory_extract_low_confidence: str
    memory_extract_idle_seconds: int
    memory_extract_sweep_interval_seconds: int
    memory_extract_batch_limit: int
    memory_extract_fallback_rule: bool
    eval_git_commit: str
    eval_dataset: str
    eval_report_dir: str
    eval_record_db: bool
    audit_log_enabled: bool
    audit_log_retention_days: int
    rate_limit_per_minute: int
    token_quota_daily_per_user: int
    cost_over_limit_action: str
    circuit_breaker_fail_threshold: int
    circuit_breaker_open_seconds: int
    circuit_breaker_half_open_max: int
    content_safety_enabled: bool
    content_safety_action: str
    prompt_registry_enabled: bool
    prompt_default_version: str
    mcp_enabled: bool
    mcp_servers_path: Path
    prometheus_url: str
    alertmanager_url: str
    dynamic_config_enabled: bool

    @classmethod
    def from_env(cls, dotenv_path: Path | None = PROJECT_ROOT / ".env") -> "Settings":
        """从 .env 与环境变量构造配置。

        参数说明：
            dotenv_path: .env 路径；传 None 时只读取当前进程环境变量。
        """
        if dotenv_path is not None and dotenv_path.exists():
            load_dotenv(dotenv_path=dotenv_path, override=False)

        postgres_host = _env_value("POSTGRES_HOST", "localhost")
        postgres_port = _env_int("POSTGRES_PORT", 5432)
        postgres_user = _env_value("POSTGRES_USER", "risk")
        postgres_password = _env_value("POSTGRES_PASSWORD", "risk_password")
        postgres_db = _env_value("POSTGRES_DB", "risk")
        default_database_url = (
            f"postgresql+psycopg://{postgres_user}:{postgres_password}"
            f"@{postgres_host}:{postgres_port}/{postgres_db}"
        )

        return cls(
            project_root=PROJECT_ROOT,
            resource_dir=PROJECT_ROOT / "resource",
            postgres_host=postgres_host,
            postgres_port=postgres_port,
            postgres_user=postgres_user,
            postgres_password=postgres_password,
            postgres_db=postgres_db,
            database_url=_env_value("DATABASE_URL", default_database_url),
            milvus_uri=_env_value("MILVUS_URI", "http://localhost:19530"),
            milvus_token=_env_value("MILVUS_TOKEN", ""),
            milvus_database=_env_value("MILVUS_DATABASE", "default"),
            milvus_dense_dim=_env_int("MILVUS_DENSE_DIM", 1024),
            milvus_dense_top_k=_env_int("MILVUS_DENSE_TOP_K", 30),
            milvus_sparse_top_k=_env_int("MILVUS_SPARSE_TOP_K", 30),
            milvus_rrf_k=_env_int("MILVUS_RRF_K", 60),
            milvus_timeout_seconds=_env_float("MILVUS_TIMEOUT_SECONDS", 10.0),
            object_endpoint=_env_value("MINIO_ENDPOINT", "localhost:9000"),
            object_access_key=_env_value("MINIO_ACCESS_KEY", "risk_minio"),
            object_secret_key=_env_value("MINIO_SECRET_KEY", "risk_minio_secret"),
            object_secure=_env_bool("MINIO_SECURE", False),
            object_region=_env_value("MINIO_REGION", "us-east-1"),
            object_public_endpoint=_env_value("MINIO_PUBLIC_ENDPOINT", "").strip()
            or _env_value("MINIO_ENDPOINT", "localhost:9000"),
            object_public_secure=_env_bool("MINIO_PUBLIC_SECURE", False),
            object_presign_expiry_seconds=_env_int(
                "MINIO_PRESIGN_EXPIRY_SECONDS", 3600
            ),
            object_bucket_images=_env_value("MINIO_BUCKET_IMAGES", "case-images"),
            object_bucket_snapshots=_env_value(
                "MINIO_BUCKET_SNAPSHOTS", "case-snapshots"
            ),
            object_bucket_artifacts=_env_value(
                "MINIO_BUCKET_ARTIFACTS", "build-artifacts"
            ),
            dashscope_api_key=_env_value("DASHSCOPE_API_KEY", ""),
            dashscope_base_url=_env_value(
                "DASHSCOPE_BASE_URL",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
            dashscope_chat_model=_env_value(
                "DASHSCOPE_CHAT_MODEL", "qwen3.7-flash"
            ),
            dashscope_supervisor_model=_env_value(
                "DASHSCOPE_SUPERVISOR_MODEL", "qwen3.8-flash"
            ),
            dashscope_embedding_model=_env_value(
                "DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4"
            ),
            dashscope_rerank_model=_env_value(
                "DASHSCOPE_RERANK_MODEL", "qwen3-rerank"
            ),
            dashscope_rerank_endpoint=_env_value(
                "DASHSCOPE_RERANK_ENDPOINT",
                "https://dashscope.aliyuncs.com/api/v1/services/rerank/"
                "text-rerank/text-rerank",
            ),
            rerank_enabled=_env_bool("RERANK_ENABLED", True),
            rerank_candidate_top_k=_env_int("RERANK_CANDIDATE_TOP_K", 30),
            rerank_timeout_seconds=_env_float("RERANK_TIMEOUT_SECONDS", 60.0),
            model_connect_timeout_seconds=_env_float(
                "MODEL_CONNECT_TIMEOUT_SECONDS", 10.0
            ),
            model_read_timeout_seconds=_env_float(
                "MODEL_READ_TIMEOUT_SECONDS", 90.0
            ),
            web_search_enabled=_env_bool("WEB_SEARCH_ENABLED", True),
            web_search_forced=_env_bool("WEB_SEARCH_FORCED", True),
            rag_empty_upgrade_web_search=_env_bool(
                "RAG_EMPTY_UPGRADE_WEB_SEARCH", True
            ),
            embedding_batch_size=_env_int("DASHSCOPE_EMBEDDING_BATCH_SIZE", 4),
            agent_max_seconds=_env_float("AGENT_MAX_SECONDS", 60),
            agent_max_steps=_env_int("AGENT_MAX_STEPS", 4),
            agent_max_model_calls=_env_int("AGENT_MAX_MODEL_CALLS", 5),
            agent_step_timeout_seconds=_env_float("AGENT_STEP_TIMEOUT_SECONDS", 20),
            smart_case_match_deadline_seconds=_env_float(
                "SMART_CASE_MATCH_DEADLINE_SECONDS", 120.0
            ),
            smart_case_match_cache_enabled=_env_bool(
                "SMART_CASE_MATCH_CACHE_ENABLED", True
            ),
            smart_case_match_cache_ttl_seconds=_env_int(
                "SMART_CASE_MATCH_CACHE_TTL_SECONDS", 21600
            ),
            langfuse_public_key=_env_value("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=_env_value("LANGFUSE_SECRET_KEY", ""),
            langfuse_host=_env_value("LANGFUSE_HOST", "http://localhost:3001"),
            langfuse_enabled=bool(
                _env_value("LANGFUSE_PUBLIC_KEY", "")
                and _env_value("LANGFUSE_SECRET_KEY", "")
            ),
            langfuse_a_route_enabled=_env_bool("LANGFUSE_A_ROUTE_ENABLED", True),
            auth_enabled=_env_bool("AUTH_ENABLED", True),
            auth_jwt_secret=_env_value(
                "AUTH_JWT_SECRET",
                "dev-only-secret-change-me-0123456789abcdef",
            ),
            auth_access_ttl_seconds=_env_int("AUTH_ACCESS_TTL_SECONDS", 900),
            auth_refresh_ttl_days=_env_int("AUTH_REFRESH_TTL_DAYS", 7),
            auth_refresh_cookie_name=_env_value(
                "AUTH_REFRESH_COOKIE_NAME", "risk_refresh_token"
            ),
            share_ttl_days=_env_int("SHARE_TTL_DAYS", 7),
            report_output_dir=Path(_env_value("REPORT_OUTPUT_DIR", str(PROJECT_ROOT / "var" / "reports"))),
            auth_cookie_secure=_env_bool("AUTH_COOKIE_SECURE", False),
            auth_cookie_samesite=_env_value("AUTH_COOKIE_SAMESITE", "lax"),
            redis_url=_env_value("REDIS_URL", "redis://localhost:6379/0"),
            idempotency_ttl_seconds=_env_int("IDEMPOTENCY_TTL_SECONDS", 3600),
            memory_flush_idle_seconds=_env_int("MEMORY_FLUSH_IDLE_SECONDS", 300),
            memory_flush_batch_size=_env_int("MEMORY_FLUSH_BATCH_SIZE", 20),
            memory_token_budget=_env_int("MEMORY_TOKEN_BUDGET", 6000),
            memory_reserve_ratio=_env_float("MEMORY_RESERVE_RATIO", 0.30),
            memory_recent_turn_limit=_env_int("MEMORY_RECENT_TURN_LIMIT", 6),
            memory_profile_ttl_seconds=_env_int("MEMORY_PROFILE_TTL_SECONDS", 1800),
            memory_extract_enabled=_env_bool("MEMORY_EXTRACT_ENABLED", True),
            memory_extract_model=_env_value("MEMORY_EXTRACT_MODEL", ""),
            memory_extract_timeout_seconds=_env_int("MEMORY_EXTRACT_TIMEOUT_SECONDS", 30),
            memory_extract_min_confidence=_env_float("MEMORY_EXTRACT_MIN_CONFIDENCE", 0.6),
            memory_extract_default_status=_env_value("MEMORY_EXTRACT_DEFAULT_STATUS", "active"),
            memory_extract_low_confidence=_env_value("MEMORY_EXTRACT_LOW_CONFIDENCE", "keep"),
            memory_extract_idle_seconds=_env_int("MEMORY_EXTRACT_IDLE_SECONDS", 120),
            memory_extract_sweep_interval_seconds=_env_int("MEMORY_EXTRACT_SWEEP_INTERVAL_SECONDS", 300),
            memory_extract_batch_limit=_env_int("MEMORY_EXTRACT_BATCH_LIMIT", 50),
            memory_extract_fallback_rule=_env_bool("MEMORY_EXTRACT_FALLBACK_RULE", False),
            eval_git_commit=_env_value("EVAL_GIT_COMMIT", "unknown"),
            eval_dataset=_env_value("EVAL_DATASET", ""),
            eval_report_dir=_env_value("EVAL_REPORT_DIR", "var/evals"),
            eval_record_db=_env_bool("EVAL_RECORD_DB", True),
            audit_log_enabled=_env_bool("AUDIT_LOG_ENABLED", True),
            audit_log_retention_days=_env_int("AUDIT_LOG_RETENTION_DAYS", 180),
            rate_limit_per_minute=_env_int("RATE_LIMIT_PER_MINUTE", 30),
            token_quota_daily_per_user=_env_int("TOKEN_QUOTA_DAILY_PER_USER", 200000),
            cost_over_limit_action=_env_value("COST_OVER_LIMIT_ACTION", "downgrade"),
            circuit_breaker_fail_threshold=_env_int("CIRCUIT_BREAKER_FAIL_THRESHOLD", 5),
            circuit_breaker_open_seconds=_env_int("CIRCUIT_BREAKER_OPEN_SECONDS", 30),
            circuit_breaker_half_open_max=_env_int("CIRCUIT_BREAKER_HALF_OPEN_MAX", 1),
            content_safety_enabled=_env_bool("CONTENT_SAFETY_ENABLED", True),
            content_safety_action=_env_value("CONTENT_SAFETY_ACTION", "reject"),
            prompt_registry_enabled=_env_bool("PROMPT_REGISTRY_ENABLED", True),
            prompt_default_version=_env_value("PROMPT_DEFAULT_VERSION", "latest"),
            mcp_enabled=_env_bool("MCP_ENABLED", False),
            mcp_servers_path=Path(_env_value("MCP_SERVERS_PATH", str(PROJECT_ROOT / "config" / "mcp_servers.json"))),
            prometheus_url=_env_value("PROMETHEUS_URL", "http://prometheus:9090"),
            dynamic_config_enabled=_env_bool("DYNAMIC_CONFIG_ENABLED", False),
            alertmanager_url=_env_value("ALERTMANAGER_URL", "http://alertmanager:9093"),
        )

    @property
    def postgres_dsn(self) -> str:
        """返回 psycopg 直接连接使用的 DSN（去掉 SQLAlchemy 驱动后缀）。"""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


__all__ = ["PROJECT_ROOT", "Settings"]
