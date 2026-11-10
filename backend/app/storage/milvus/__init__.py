"""Milvus 向量存储实现：文档块检索。"""
"""Milvus 向量存储访问。"""

from .client import build_milvus_client
from .collections import CHUNK_COLLECTION, CASE_COLLECTION, ensure_collections, list_collections

__all__ = [
    "build_milvus_client",
    "CASE_COLLECTION",
    "CHUNK_COLLECTION",
    "ensure_collections",
    "list_collections",
]
