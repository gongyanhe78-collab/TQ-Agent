"""存储层：PG / Milvus / MinIO / Redis 接口与实现。"""
"""存储层：PostgreSQL、Milvus 与 S3 兼容对象存储。"""

from .initializer import initialize_storage

__all__ = ["initialize_storage"]
