"""个例级向量写入与查询。"""

from __future__ import annotations

import json

from app.core.config import Settings
from app.domain.models import ParsedCase

from .client import build_milvus_client
from .collections import CASE_COLLECTION


def delete_case_vectors(settings: Settings, case_ids: list[str]) -> None:
    """按 case_id 删除旧个例向量。"""
    normalized = [item for item in dict.fromkeys(case_ids) if item]
    if not normalized:
        return
    client = build_milvus_client(settings)
    try:
        client.delete(
            collection_name=CASE_COLLECTION,
            filter=f"case_id in {json.dumps(normalized, ensure_ascii=False)}",
        )
        client.flush(collection_name=CASE_COLLECTION)
    finally:
        client.close()


def insert_case_vectors(
    settings: Settings,
    cases: list[ParsedCase],
    embeddings: list[list[float]],
) -> int:
    """写入个例级画像向量。"""
    if len(cases) != len(embeddings):
        raise RuntimeError(
            f"个例与向量数量不一致：{len(cases)} != {len(embeddings)}"
        )
    if not cases:
        return 0
    rows = [
        {
            "case_id": str(parsed_case.case.case_id),
            "content_type": "case_profile",
            "embedding": vector,
            "year": int(parsed_case.case.year or 0),
            "disaster_codes": [item.disaster_name for item in parsed_case.disasters],
            "region_codes": [item.region_name for item in parsed_case.regions],
        }
        for parsed_case, vector in zip(cases, embeddings, strict=True)
    ]
    client = build_milvus_client(settings)
    try:
        client.insert(collection_name=CASE_COLLECTION, data=rows)
        client.flush(collection_name=CASE_COLLECTION)
    finally:
        client.close()
    return len(rows)


def query_case_vectors(settings: Settings, case_ids: list[str]) -> list[dict]:
    """按 case_id 查询个例向量元数据。"""
    normalized = [item for item in dict.fromkeys(case_ids) if item]
    if not normalized:
        return []
    client = build_milvus_client(settings)
    try:
        return list(
            client.query(
                collection_name=CASE_COLLECTION,
                filter=f"case_id in {json.dumps(normalized, ensure_ascii=False)}",
                output_fields=["case_id", "content_type"],
                limit=1000,
            )
        )
    finally:
        client.close()


def delete_stale_case_vectors(settings: Settings, current_case_ids: list[str]) -> int:
    """删除不在当前数据库个例集合中的陈旧个例向量。"""
    current = {str(item) for item in current_case_ids if item}
    client = build_milvus_client(settings)
    try:
        rows = client.query(
            collection_name=CASE_COLLECTION,
            filter='case_id != ""',
            output_fields=["case_id"],
            limit=10000,
        )
        stale = [str(row["case_id"]) for row in rows if str(row["case_id"]) not in current]
        if stale:
            client.delete(
                collection_name=CASE_COLLECTION,
                filter=f"case_id in {json.dumps(stale, ensure_ascii=False)}",
            )
            client.flush(collection_name=CASE_COLLECTION)
        return len(stale)
    finally:
        client.close()
