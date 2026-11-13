"""S3 兼容对象存储的图片对象读写。"""

from __future__ import annotations

import io
from datetime import timedelta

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


def presigned_get_url(
    settings: Settings,
    bucket: str,
    object_key: str,
    expires_seconds: int | None = None,
) -> str:
    """生成浏览器可直接访问的短期 GET URL。

    参数说明：
        settings: 项目配置，公开端点用于生成浏览器可达的签名域名。
        bucket: 对象存储 bucket。
        object_key: 对象键。
        expires_seconds: 有效期秒数；为空时使用配置默认值。
    返回：
        预签名 HTTP/HTTPS URL。
    """
    expiry = max(1, expires_seconds or settings.object_presign_expiry_seconds)
    # 签名必须使用浏览器实际访问的公开端点，避免生产环境返回内网域名。
    client = build_object_client(
        settings,
        endpoint=settings.object_public_endpoint,
        secure=settings.object_public_secure,
    )
    return client.presigned_get_object(
        bucket,
        object_key,
        expires=timedelta(seconds=expiry),
    )
