"""S3 兼容对象存储的图片对象读写。"""

from __future__ import annotations

import io

from app.core.config import Settings

from .client import build_object_client


def put_bytes(
    settings: Settings,
    bucket: str,
    object_key: str,
    data: bytes,
    content_type: str = "image/png",
) -> None:
    """上传二进制对象。"""
    client = build_object_client(settings)
    client.put_object(
        bucket,
        object_key,
        io.BytesIO(data),
        length=len(data),
        content_type=content_type,
    )


def delete_prefix(settings: Settings, bucket: str, prefix: str) -> int:
    """删除指定前缀下的全部对象，返回删除数量。"""
    client = build_object_client(settings)
    deleted = 0
    for item in client.list_objects(bucket, prefix=prefix, recursive=True):
        client.remove_object(bucket, item.object_name)
        deleted += 1
    return deleted


def list_object_names(settings: Settings, bucket: str, prefix: str = "") -> list[str]:
    """列出 bucket 下指定前缀的对象名。"""
    client = build_object_client(settings)
    return [
        item.object_name
        for item in client.list_objects(bucket, prefix=prefix, recursive=True)
    ]
