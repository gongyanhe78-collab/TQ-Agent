"""Milvus 客户端构造。"""

from __future__ import annotations

from pymilvus import MilvusClient

from app.core.config import Settings


def build_milvus_client(settings: Settings) -> MilvusClient:
    """构造 Milvus 客户端。

    参数说明：
        settings: 项目配置，提供 URI、token、database 与超时。
    返回：
        MilvusClient 实例；调用方负责按需关闭。
    """
    return MilvusClient(
        uri=settings.milvus_uri,
        token=settings.milvus_token or None,
        db_name=settings.milvus_database,
        timeout=settings.milvus_timeout_seconds,
    )
