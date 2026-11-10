"""MinIO 对象存储实现：图件与快照。"""
"""S3 兼容对象存储访问。"""

from .buckets import bucket_names, ensure_buckets, list_buckets
from .client import build_object_client
from .objects import delete_prefix, list_object_names, put_bytes

__all__ = [
    "build_object_client",
    "bucket_names",
    "ensure_buckets",
    "list_buckets",
    "put_bytes",
    "delete_prefix",
    "list_object_names",
]
