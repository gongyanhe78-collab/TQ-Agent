"""Milvus collection 初始化：个例画像与文本块混合索引。"""

from __future__ import annotations

from pymilvus import DataType, Function, FunctionType

from app.core.config import Settings

from .client import build_milvus_client

CASE_COLLECTION = "case_embedding"
CHUNK_COLLECTION = "chunk_embedding"


def ensure_collections(settings: Settings) -> dict:
    """确保两个 Milvus collection 存在，已存在时保持不变。

    参数说明：
        settings: 项目配置。
    返回：
        包含 status 与 collections 的初始化结果。
    """
    client = build_milvus_client(settings)
    try:
        _ensure_case_collection(client, settings.milvus_dense_dim)
        _ensure_chunk_collection(client, settings.milvus_dense_dim)
        return {"status": "ok", "collections": list_collections(settings)}
    finally:
        client.close()


def list_collections(settings: Settings) -> list[str]:
    """列出当前 Milvus database 中的 collection。"""
    client = build_milvus_client(settings)
    try:
        return list(client.list_collections())
    finally:
        client.close()


def _ensure_case_collection(client, dimension: int) -> None:
    """创建个例级画像 collection；已存在时跳过。"""
    if client.has_collection(CASE_COLLECTION):
        return

    schema = client.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field(
        field_name="id",
        datatype=DataType.INT64,
        is_primary=True,
        auto_id=True,
    )
    schema.add_field(
        field_name="case_id",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(
        field_name="content_type",
        datatype=DataType.VARCHAR,
        max_length=32,
    )
    schema.add_field(
        field_name="embedding",
        datatype=DataType.FLOAT_VECTOR,
        dim=dimension,
    )
    schema.add_field(field_name="year", datatype=DataType.INT64)
    schema.add_field(
        field_name="disaster_codes",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=32,
        max_length=64,
    )
    schema.add_field(
        field_name="region_codes",
        datatype=DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_capacity=32,
        max_length=64,
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_name="case_embedding_idx",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    client.create_collection(
        collection_name=CASE_COLLECTION,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )


def _ensure_chunk_collection(client, dimension: int) -> None:
    """创建文本块混合索引 collection；已存在时跳过。"""
    if client.has_collection(CHUNK_COLLECTION):
        return

    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=128,
    )
    schema.add_field(
        field_name="case_id",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(
        field_name="case_code",
        datatype=DataType.VARCHAR,
        max_length=64,
    )
    schema.add_field(
        field_name="chunk_type",
        datatype=DataType.VARCHAR,
        max_length=32,
    )
    schema.add_field(
        field_name="title",
        datatype=DataType.VARCHAR,
        max_length=512,
    )
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=8192,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},
    )
    schema.add_field(
        field_name="dense_vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=dimension,
    )
    schema.add_field(
        field_name="sparse_vector",
        datatype=DataType.SPARSE_FLOAT_VECTOR,
    )
    schema.add_field(field_name="seq", datatype=DataType.INT64)
    schema.add_function(
        Function(
            name="text_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse_vector"],
        )
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vector",
        index_name="dense_vector_idx",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_name="sparse_vector_idx",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
        params={"bm25_k1": 1.2, "bm25_b": 0.75},
    )
    client.create_collection(
        collection_name=CHUNK_COLLECTION,
        schema=schema,
        index_params=index_params,
        consistency_level="Strong",
    )
