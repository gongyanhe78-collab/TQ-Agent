"""Milvus 稠密向量、BM25 稀疏向量与 RRF 融合检索。"""

from __future__ import annotations

import json
import threading
from typing import Any

from pymilvus import AnnSearchRequest, RRFRanker

from app.core.config import Settings
from app.services.query.models import CaseEvidence, ChunkEvidence
from app.storage.milvus.client import build_milvus_client
from app.storage.milvus.collections import CASE_COLLECTION, CHUNK_COLLECTION


class MilvusHybridRetriever:
    """执行文本块混合检索与个例画像相似检索。

    参数说明：
        settings: Milvus 与检索参数配置。
        client: 可注入的 MilvusClient；为空时懒加载并缓存唯一共享客户端（永不关闭）。
    """

    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        self._client = client
        self._shared_client: Any | None = None
        self._lock = threading.Lock()

    def search_chunks(
        self,
        question: str,
        embedding: list[float],
        case_ids: list[str] | None = None,
        top_k: int = 10,
    ) -> list[ChunkEvidence]:
        """执行 dense + sparse 混合召回并按 RRF 融合。

        参数说明：
            question: 原始问题，同时作为 BM25 查询文本。
            embedding: 问题的稠密向量，维度需与 collection 一致。
            case_ids: PostgreSQL 产出的个例白名单；None 表示不限制，空列表表示无结果。
            top_k: 最终返回证据数。
        """
        if case_ids == []:
            return []
        client, owned = self._client_or_new()
        try:
            expression = build_case_expr(case_ids)
            requests = [
                AnnSearchRequest(
                    data=[embedding],
                    anns_field="dense_vector",
                    param={"metric_type": "COSINE", "params": {"ef": 64}},
                    limit=max(top_k, self.settings.milvus_dense_top_k),
                    expr=expression or None,
                ),
                AnnSearchRequest(
                    data=[question],
                    anns_field="sparse_vector",
                    param={"metric_type": "BM25"},
                    limit=max(top_k, self.settings.milvus_sparse_top_k),
                    expr=expression or None,
                ),
            ]
            rows = client.hybrid_search(
                collection_name=CHUNK_COLLECTION,
                reqs=requests,
                ranker=RRFRanker(k=self.settings.milvus_rrf_k),
                limit=top_k,
                output_fields=[
                    "chunk_id", "case_id", "case_code", "chunk_type",
                    "title", "text", "seq",
                ],
            )
            return normalize_hybrid_hits(_flatten_search_rows(rows))
        finally:
            if owned:
                client.close()

    def search_cases(
        self,
        embedding: list[float],
        case_ids: list[str] | None = None,
        top_k: int = 10,
    ) -> list[CaseEvidence]:
        """按个例画像向量召回相似个例。

        参数说明：
            embedding: 问题或目标个例画像的稠密向量。
            case_ids: 可选的个例白名单；空列表表示无结果。
            top_k: 返回个例数。
        """
        if case_ids == []:
            return []
        client, owned = self._client_or_new()
        try:
            rows = client.search(
                collection_name=CASE_COLLECTION,
                data=[embedding],
                anns_field="embedding",
                search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=top_k,
                filter=build_case_expr(case_ids) or None,
                output_fields=["case_id"],
            )
            return normalize_case_hits(_flatten_search_rows(rows))
        finally:
            if owned:
                client.close()

    def get_case_embedding(self, case_id: str) -> list[float] | None:
        """读取参照个例的画像向量。

        参数说明：
            case_id: 目标个例标识。
        返回：
            稠密向量；个例不存在或数值非法时返回 None。
        """
        normalized = str(case_id or "").strip()
        if not normalized:
            return None
        client, owned = self._client_or_new()
        try:
            rows = client.query(
                collection_name=CASE_COLLECTION,
                filter=build_case_expr([normalized]),
                output_fields=["case_id", "embedding"],
                limit=1,
            )
            for row in rows or []:
                entity = _entity(row)
                raw_vector = entity.get("embedding")
                if not isinstance(raw_vector, (list, tuple)) or not raw_vector:
                    continue
                try:
                    return [float(value) for value in raw_vector]
                except (TypeError, ValueError):
                    return None
            return None
        finally:
            if owned:
                client.close()

    def _client_or_new(self) -> tuple[Any, bool]:
        """返回注入客户端或进程内缓存的共享客户端（懒加载、永不关闭）。

        说明：pymilvus 按 uri+db 全局共享底层连接，若每次检索都“创建→close”，
        并发调用会触发 closed channel 竞态；因此这里只缓存一个客户端，
        owned 恒为 False，调用方不得关闭。
        """
        if self._client is not None:
            return self._client, False
        with self._lock:
            if self._shared_client is None:
                self._shared_client = build_milvus_client(self.settings)
        return self._shared_client, False


def build_case_expr(case_ids: list[str] | None) -> str:
    """构造 Milvus 安全过滤表达式；None 返回空表达式。"""
    if case_ids is None:
        return ""
    normalized = [str(item) for item in dict.fromkeys(case_ids) if item]
    if not normalized:
        return ""
    return f"case_id in {json.dumps(normalized, ensure_ascii=False)}"


def normalize_hybrid_hits(rows: list[dict[str, Any]]) -> list[ChunkEvidence]:
    """把 Milvus 混合检索结果统一成文本证据。

    参数说明：
        rows: Milvus hybrid_search 的命中字典列表。
    """
    hits: list[ChunkEvidence] = []
    for row in rows:
        entity = _entity(row)
        chunk_id = str(entity.get("chunk_id") or row.get("id") or "")
        case_id = str(entity.get("case_id") or "")
        if not chunk_id or not case_id:
            continue
        hits.append(
            ChunkEvidence(
                chunk_id=chunk_id,
                case_id=case_id,
                case_code=str(entity.get("case_code") or ""),
                chunk_type=str(entity.get("chunk_type") or ""),
                title=str(entity.get("title") or ""),
                text=str(entity.get("text") or ""),
                score=float(row.get("distance", row.get("score", 0.0)) or 0.0),
                seq=int(entity.get("seq") or 0),
            )
        )
    return hits


def normalize_case_hits(rows: list[dict[str, Any]]) -> list[CaseEvidence]:
    """把 Milvus 个例检索结果转换为带分数的个例标识。"""
    results: list[CaseEvidence] = []
    for row in rows:
        entity = _entity(row)
        case_id = str(entity.get("case_id") or row.get("id") or "")
        if not case_id:
            continue
        results.append(
            CaseEvidence(
                case_id=case_id,
                case_code="",
                title="",
                start_date=None,
                end_date=None,
                score=float(row.get("distance", row.get("score", 0.0)) or 0.0),
            )
        )
    return results


def _entity(row: dict[str, Any]) -> dict[str, Any]:
    """读取 entity 子字典，并兼容扁平返回结构。"""
    entity = row.get("entity")
    return entity if isinstance(entity, dict) else row


def _flatten_search_rows(rows: Any) -> list[dict[str, Any]]:
    """把按 query 分组的 Milvus 结果展平为单层列表。"""
    if not rows:
        return []
    if isinstance(rows, list) and rows and isinstance(rows[0], list):
        return [item for group in rows for item in group]
    return list(rows)
