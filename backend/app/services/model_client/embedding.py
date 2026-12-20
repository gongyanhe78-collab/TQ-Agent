"""DashScope OpenAI 兼容 Embedding 客户端。"""

from __future__ import annotations

import time
from typing import Any

import requests

from app.core.config import Settings
from app.observability.metrics import (
    record_model_call,
    record_model_duration,
    record_model_status,
)
from app.services.cost.collector import current_usage_collector
from app.services.cost.token_estimator import estimate_tokens


class DashScopeEmbeddingClient:
    """调用 text-embedding-v4 生成运行期与构建期稠密向量。

    参数说明：
        settings: 项目配置，提供 API Key、Base URL、模型名与向量维度。
        session: 可注入的 requests.Session，便于复用连接与单元测试。
    """

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()

    def is_available(self) -> bool:
        """是否已配置云端 Embedding 访问凭据。"""
        return bool(self.settings.dashscope_api_key)

    def expected_dimension(self) -> int:
        """返回 Milvus collection 要求的向量维度。"""
        return self.settings.milvus_dense_dim

    def embed_query(self, text: str) -> list[float]:
        """为单个查询文本生成向量。

        参数说明：
            text: 用户问题或检索查询。
        返回：
            与 collection 维度一致的稠密向量。
        """
        vectors = self.embed_texts([text])
        if not vectors:
            raise RuntimeError("Embedding 服务未返回查询向量")
        return vectors[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量生成向量，并校验数量与维度。

        参数说明：
            texts: 待向量化文本列表。
        返回：
            与输入顺序一致的稠密向量列表。
        """
        if not texts:
            return []
        if not self.is_available():
            raise RuntimeError("未配置 DASHSCOPE_API_KEY，无法生成向量")

        endpoint = f"{self.settings.dashscope_base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.settings.dashscope_api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        batch_size = max(1, self.settings.embedding_batch_size)
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            started = time.perf_counter()
            model = self.settings.dashscope_embedding_model
            try:
                response = self.session.post(
                    endpoint,
                    headers=headers,
                    json={
                        "model": model,
                        "input": batch,
                    },
                    timeout=60,
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        f"Embedding 请求失败：HTTP {response.status_code} "
                        f"{response.text[:200]}"
                    )
            except Exception:
                record_model_status("embedding", model, "error")
                record_model_duration("embedding", model, time.perf_counter() - started)
                collector = current_usage_collector()
                if collector is not None:
                    collector.record(
                        model=model,
                        kind="embedding",
                        input_tokens=estimate_tokens("".join(batch)),
                        output_tokens=0,
                        token_source="estimate",
                        duration_seconds=time.perf_counter() - started,
                        status="error",
                    )
                raise
            vectors.extend(_parse_embedding_response(response.json(), len(batch)))
            record_model_call(
                "embedding",
                input_tokens=estimate_tokens("".join(batch)),
                output_tokens=0,
            )
            record_model_status("embedding", model, "success")
            record_model_duration("embedding", model, time.perf_counter() - started)
            collector = current_usage_collector()
            if collector is not None:
                collector.record(
                    model=model,
                    kind="embedding",
                    input_tokens=estimate_tokens("".join(batch)),
                    output_tokens=0,
                    token_source="estimate",
                    duration_seconds=time.perf_counter() - started,
                    status="success",
                )

        expected_dim = self.expected_dimension()
        for vector in vectors:
            if len(vector) != expected_dim:
                raise RuntimeError(
                    f"向量维度不匹配：模型返回 {len(vector)}，配置要求 {expected_dim}"
                )
        return vectors


def _parse_embedding_response(
    payload: dict[str, Any],
    expected_count: int,
) -> list[list[float]]:
    """解析 Embedding 响应并按 index 恢复输入顺序。"""
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise RuntimeError("Embedding 响应数量与输入不一致")
    ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
    return [[float(value) for value in item["embedding"]] for item in ordered]
