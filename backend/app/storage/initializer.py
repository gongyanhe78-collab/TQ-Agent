"""三存储统一初始化入口。"""

from __future__ import annotations

from app.core.config import Settings

from .milvus.collections import ensure_collections
from .minio.buckets import ensure_buckets
from .postgres.schema import initialize_schema
from .postgres.seed import seed_taxonomy


def _initialize_postgres(settings: Settings) -> dict:
    """初始化 PostgreSQL 表结构并写入字典种子数据。"""
    result = initialize_schema(settings)
    result["seed"] = seed_taxonomy(settings)
    return result


def initialize_storage(settings: Settings | None = None) -> dict:
    """依次初始化 PostgreSQL、Milvus 与对象存储。

    参数说明：
        settings: 项目配置；为空时从 .env 读取。
    返回：
        三类存储的初始化结果；任一失败会记录 failed，不阻断其他存储初始化。
    """
    settings = settings or Settings.from_env()
    results: dict[str, dict] = {}
    steps = (
        ("postgres", _initialize_postgres),
        ("milvus", ensure_collections),
        ("object_storage", ensure_buckets),
    )
    for name, initializer in steps:
        try:
            results[name] = initializer(settings)
        except Exception as exc:  # noqa: BLE001 - 初始化结果需要逐项返回给构建器
            results[name] = {"status": "failed", "error": str(exc)}
    results["status"] = (
        "ok"
        if all(item.get("status") == "ok" for item in results.values())
        else "failed"
    )
    return results
