"""S3 兼容对象存储客户端构造。"""

from __future__ import annotations

from minio import Minio

from app.core.config import Settings


def build_object_client(
    settings: Settings,
    endpoint: str | None = None,
    secure: bool | None = None,
) -> Minio:
    """构造 S3 兼容客户端。

    参数说明：
        settings: 项目配置，提供 endpoint、访问密钥与 secure 开关。
        endpoint: 可选端点覆盖，用于为浏览器生成公开预签名 URL。
        secure: 可选协议覆盖。
    返回：
        Minio 客户端；本地 SeaweedFS、MinIO 与云 OSS 均使用同一接口。
    """
    return Minio(
        endpoint=endpoint or settings.object_endpoint,
        access_key=settings.object_access_key,
        secret_key=settings.object_secret_key,
        secure=settings.object_secure if secure is None else secure,
        # 显式指定区域：避免 minio-py 预签名时向对象存储发起 GetBucketLocation
        # 网络请求（对象存储未启动时会导致请求长时间挂起）。
        region=settings.object_region,
    )
