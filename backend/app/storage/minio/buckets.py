"""对象存储 bucket 初始化与查询。"""

from __future__ import annotations

from app.core.config import Settings

from .client import build_object_client


def bucket_names(settings: Settings) -> tuple[str, ...]:
    """返回项目使用的三个 bucket 名称。"""
    return (
        settings.object_bucket_images,
        settings.object_bucket_snapshots,
        settings.object_bucket_artifacts,
    )


def ensure_buckets(settings: Settings) -> dict:
    """确保三个 bucket 存在，已存在时保持不变。

    参数说明：
        settings: 项目配置。
    返回：
        包含 status、created 与 buckets 的初始化结果。
    """
    client = build_object_client(settings)
    created: list[str] = []
    for name in bucket_names(settings):
        if not client.bucket_exists(name):
            client.make_bucket(name)
            created.append(name)
    return {
        "status": "ok",
        "created": created,
        "buckets": list_buckets(settings),
    }


def list_buckets(settings: Settings) -> list[str]:
    """列出当前对象存储中的 bucket 名称。"""
    client = build_object_client(settings)
    return [bucket.name for bucket in client.list_buckets()]
