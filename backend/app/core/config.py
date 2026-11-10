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
        object_bucket_images/object_bucket_snapshots/object_bucket_artifacts:
            三类对象存储 bucket 名称。
        dashscope_api_key/dashscope_base_url: DashScope OpenAI 兼容接口配置。
        dashscope_chat_model/dashscope_embedding_model: 对话与向量模型名称。
        embedding_batch_size: 单次向量请求的文本条数。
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
    object_bucket_images: str
    object_bucket_snapshots: str
    object_bucket_artifacts: str
    dashscope_api_key: str
    dashscope_base_url: str
    dashscope_chat_model: str
    dashscope_embedding_model: str
    embedding_batch_size: int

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
            dashscope_embedding_model=_env_value(
                "DASHSCOPE_EMBEDDING_MODEL", "text-embedding-v4"
            ),
            embedding_batch_size=_env_int("DASHSCOPE_EMBEDDING_BATCH_SIZE", 4),
        )

    @property
    def postgres_dsn(self) -> str:
        """返回 psycopg 直接连接使用的 DSN（去掉 SQLAlchemy 驱动后缀）。"""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://")


__all__ = ["PROJECT_ROOT", "Settings"]
