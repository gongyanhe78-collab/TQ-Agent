"""文本块向量的 Milvus 写入与删除。"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.domain.models import TextChunk

from .client import build_milvus_client
from .collections import CHUNK_COLLECTION


def delete_chunk_vectors(settings: Settings, case_ids: list[str]) -> None:
    """按 case_id 删除旧文本块向量，保证重建幂等。"""
    normalized = [case_id for case_id in dict.fromkeys(case_ids) if case_id]
    if not normalized:
        return
    client = build_milvus_client(settings)
    try:
        client.delete(
            collection_name=CHUNK_COLLECTION,
            filter=f"case_id in {json.dumps(normalized, ensure_ascii=False)}",
        )
        client.flush(collection_name=CHUNK_COLLECTION)
    finally:
        client.close()


def insert_chunk_vectors(
    settings: Settings,
    chunks: list[TextChunk],
    embeddings: list[list[float]],
) -> int:
    """写入文本块稠密向量；稀疏向量由 Milvus BM25 Function 自动生成。"""
    if len(chunks) != len(embeddings):
        raise RuntimeError(
            f"文本块与向量数量不一致：{len(chunks)} != {len(embeddings)}"
        )
    if not chunks:
        return 0
    rows = [
        {
            "chunk_id": str(chunk.chunk_id),
            "case_id": str(chunk.case_id or ""),
            "case_code": str(chunk.case_code or ""),
            "chunk_type": chunk.chunk_type,
            "title": chunk.title,
            "text": chunk.content,
            "dense_vector": vector,
            "seq": int(chunk.seq),
        }
        for chunk, vector in zip(chunks, embeddings, strict=True)
    ]
    client = build_milvus_client(settings)
    try:
        client.insert(collection_name=CHUNK_COLLECTION, data=rows)
        client.flush(collection_name=CHUNK_COLLECTION)
    finally:
        client.close()
    return len(rows)


def query_chunk_vectors(settings: Settings, case_codes: list[str]) -> list[dict]:
    """按 case_code 查询已写入的文本块向量元数据。"""
    normalized = [code for code in dict.fromkeys(case_codes) if code]
    if not normalized:
        return []
    client = build_milvus_client(settings)
    try:
        return list(
            client.query(
                collection_name=CHUNK_COLLECTION,
                filter=f"case_code in {json.dumps(normalized, ensure_ascii=False)}",
                output_fields=["chunk_id", "case_code", "title"],
                limit=10000,
            )
        )
    finally:
        client.close()
