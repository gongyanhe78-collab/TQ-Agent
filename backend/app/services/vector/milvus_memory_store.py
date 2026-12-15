# -*- coding: utf-8 -*-
"""Milvus 长期记忆向量适配器：所有查询强制绑定 user_id 过滤，返回安全字典。"""
from __future__ import annotations

import threading
from typing import Any

from app.core.config import Settings
from app.storage.milvus.client import build_milvus_client

MEMORY_COLLECTION = "memory_items"


def build_user_filter(user_id: str) -> str:
    """构造参数化用户过滤表达式，真实 user_id 不进入表达式字符串。"""
    normalized = str(user_id or "").strip()
    if not normalized:
        raise ValueError("user_id 不能为空")
    return "user_id == {user_id}"


def build_user_filter_params(user_id: str) -> dict[str, Any]:
    """返回用户过滤表达式参数。"""
    return {"user_id": str(user_id or "").strip()}


class MilvusMemoryStore:
    """把 Milvus 作为长期记忆的向量索引，权威记忆事实保留在 PostgreSQL。

    参数说明：
        settings: 项目配置（Milvus 连接、维度、检索参数）。
        collection_name: 记忆集合名，默认 memory_items。
        client: 可注入的 MilvusClient；为空时懒加载进程级唯一客户端。
    """

    backend = "milvus"

    def __init__(
        self,
        settings: Settings,
        collection_name: str = MEMORY_COLLECTION,
        client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.collection_name = str(collection_name)
        self.dimension = max(1, int(settings.milvus_dense_dim))
        self._client = client
        self._lock = threading.Lock()
        self._closed = False

    def upsert_memories(self, memories: list[dict[str, Any]]) -> None:
        """保存或更新记忆索引副本，不修改 PostgreSQL 权威事实。"""
        self._ensure_open()
        rows = [
            row for memory in memories
            for row in [self._memory_row(memory)]
            if row is not None
        ]
        if not rows:
            return
        client = self._ensure_collection()
        client.upsert(collection_name=self.collection_name, data=rows)

    def save(self, memories: list[dict[str, Any]]) -> None:
        """兼容直接保存记忆的调用语义。"""
        self.upsert_memories(memories)

    def delete_memories(
        self,
        memory_ids: list[str],
        *,
        user_id: str,
    ) -> None:
        """按用户删除记忆索引，跨用户 ID 不产生任何副作用。"""
        self._ensure_open()
        normalized = [
            str(memory_id)
            for memory_id in dict.fromkeys(memory_ids)
            if str(memory_id)
        ]
        if not normalized:
            return
        client = self._ensure_collection()
        expr = build_user_filter(user_id)
        expr_params = build_user_filter_params(user_id)
        client.delete(
            collection_name=self.collection_name,
            filter=f"memory_id in {normalized} and {expr}",
            filter_params=expr_params,
        )

    def delete(self, memory_ids: list[str], *, user_id: str) -> None:
        """兼容直接删除记忆的调用语义。"""
        self.delete_memories(memory_ids, user_id=user_id)

    def query_by_user(
        self,
        user_id: str,
        embedding: list[float],
        top_k: int,
        query: Any | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """只在指定用户的记忆范围内执行稠密 + BM25 混合检索，返回安全字典。"""
        self._ensure_open()
        resolved_embedding = [float(value) for value in (embedding or [])]
        if not resolved_embedding or int(top_k) <= 0:
            return []
        client = self._ensure_collection()
        expr = build_user_filter(user_id)
        expr_params = build_user_filter_params(user_id)
        query_text = str((query or {}).get("query_text") or "") if isinstance(query, dict) else str(query or "")
        try:
            from pymilvus import AnnSearchRequest, RRFRanker

            requests = [
                AnnSearchRequest(
                    data=[resolved_embedding],
                    anns_field="dense_vector",
                    param={"metric_type": "COSINE"},
                    limit=self.settings.milvus_dense_top_k,
                    expr=expr,
                    expr_params=expr_params,
                ),
            ]
            if query_text:
                requests.append(
                    AnnSearchRequest(
                        data=[query_text],
                        anns_field="sparse_vector",
                        param={"metric_type": "BM25"},
                        limit=self.settings.milvus_sparse_top_k,
                        expr=expr,
                        expr_params=expr_params,
                    )
                )
            rows = client.hybrid_search(
                collection_name=self.collection_name,
                reqs=requests,
                ranker=RRFRanker(k=self.settings.milvus_rrf_k),
                limit=max(1, int(top_k)),
                output_fields=[
                    "memory_id", "user_id", "memory_type", "sensitivity",
                    "status", "summary", "source_message_id", "version",
                ],
            )
            return [self._hit_to_memory(hit) for hit in _flatten_search_rows(rows)]
        except Exception:
            raise

    def rebuild(self, user_id: str | None = None) -> None:
        """索引重建由上层（MemoryService）按 PG 权威事实驱动，本方法仅校验可用。"""
        self._ensure_open()
        self._ensure_collection()

    def health(self) -> dict[str, Any]:
        """返回记忆后端生命周期状态，不强制连接。"""
        return {
            "backend": self.backend,
            "collection": self.collection_name,
            "dimension": self.dimension,
            "health_status": "closed" if self._closed else "lazy",
            "detail": "长期记忆向量索引（PG 权威，Milvus 可重建）",
        }

    def close(self) -> None:
        """幂等关闭客户端。"""
        self._closed = True
        self._client = None

    # ---------- 内部实现 ----------

    def _memory_row(self, memory: dict[str, Any]) -> dict[str, Any] | None:
        """把记忆字典投影为 Milvus 行；缺 user_id 或正文时跳过。"""
        if not isinstance(memory, dict):
            return None
        user_id = str(memory.get("user_id") or "").strip()
        memory_id = str(memory.get("memory_id") or "").strip()
        dense_vector = list(memory.get("dense_vector") or [])
        if not user_id or not memory_id or not dense_vector:
            return None
        return {
            "memory_id": memory_id,
            "user_id": user_id,
            "session_id": str(memory.get("session_id") or ""),
            "memory_type": str(memory.get("memory_type") or ""),
            "sensitivity": str(memory.get("sensitivity") or "normal"),
            "status": str(memory.get("status") or "active"),
            "summary": str(memory.get("summary") or memory.get("content") or "")[:4096],
            "dense_vector": [float(value) for value in dense_vector],
            "source_message_id": int(memory.get("source_message_id") or 0),
            "version": int(memory.get("version") or 1),
            "created_at": _to_epoch_seconds(memory.get("created_at")),
        }

    def _hit_to_memory(self, hit: dict[str, Any]) -> dict[str, Any]:
        """把向量命中投影为接口可见的记忆字段，不暴露原始向量。"""
        entity = dict(hit.get("entity") or hit)
        return {
            "memory_id": str(entity.get("memory_id") or ""),
            "user_id": str(entity.get("user_id") or ""),
            "memory_type": str(entity.get("memory_type") or ""),
            "content": str(entity.get("summary") or ""),
            "confidence": 0.0,
            "sensitivity": str(entity.get("sensitivity") or "normal"),
            "status": str(entity.get("status") or "active"),
            "version": int(entity.get("version") or 1),
            "source_message_id": entity.get("source_message_id"),
            "metadata": {},
        }

    def _ensure_collection(self) -> Any:
        """延迟创建 Milvus 客户端并保证记忆集合存在。"""
        client = self._get_client()
        if client.has_collection(self.collection_name):
            return client
        with self._lock:
            if client.has_collection(self.collection_name):
                return client
            from pymilvus import DataType, Function, FunctionType

            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("memory_id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("user_id", DataType.VARCHAR, max_length=64)
            schema.add_field("session_id", DataType.VARCHAR, max_length=64)
            schema.add_field("memory_type", DataType.VARCHAR, max_length=32)
            schema.add_field("sensitivity", DataType.VARCHAR, max_length=16)
            schema.add_field("status", DataType.VARCHAR, max_length=16)
            schema.add_field(
                "summary", DataType.VARCHAR, max_length=4096,
                enable_analyzer=True, analyzer_params={"type": "chinese"},
            )
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dimension)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            schema.add_field("source_message_id", DataType.INT64)
            schema.add_field("version", DataType.INT64)
            schema.add_field("created_at", DataType.INT64)
            schema.add_function(
                Function(
                    name="memory_bm25",
                    function_type=FunctionType.BM25,
                    input_field_names=["summary"],
                    output_field_names=["sparse_vector"],
                )
            )
            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="dense_vector", index_name="dense_vector_idx",
                index_type="FLAT", metric_type="COSINE",
            )
            index_params.add_index(
                field_name="sparse_vector", index_name="sparse_vector_idx",
                index_type="SPARSE_INVERTED_INDEX", metric_type="BM25",
                params={"bm25_k1": 1.2, "bm25_b": 0.75},
            )
            client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
                consistency_level="Strong",
            )
            return client

    def _get_client(self) -> Any:
        """延迟创建 Milvus 客户端，启动阶段不强制连接。"""
        self._ensure_open()
        if self._client is None:
            self._client = build_milvus_client(self.settings)
        return self._client

    def _ensure_open(self) -> None:
        """阻止关闭后的 Milvus 资源继续被业务使用。"""
        if self._closed:
            raise RuntimeError("Milvus memory vector store is closed")


def _to_epoch_seconds(value: Any) -> int:
    """把 created_at 归一化为 epoch 秒（Milvus INT64 字段要求）。

    说明：memory_repository._memory_dict 返回带时区的 ISO 字符串，
    兼容传入 epoch 数值/字符串两种情况；解析失败时返回 0 避免阻断写入。
    """
    if value is None or value == "":
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    from datetime import datetime
    try:
        parsed = datetime.fromisoformat(text)
        return int(parsed.timestamp())
    except (TypeError, ValueError):
        return 0


def _flatten_search_rows(rows: list[Any]) -> list[dict[str, Any]]:
    """把 pymilvus hybrid_search 结果展平为每行一个字典。"""
    flattened: list[dict[str, Any]] = []
    for row in rows:
        for item in row or []:
            if hasattr(item, "to_dict"):
                data = dict(item.to_dict())
            elif isinstance(item, dict):
                data = dict(item)
            else:
                data = {"entity": dict(getattr(item, "entity", {}) or {})}
            flattened.append(data)
    return flattened
