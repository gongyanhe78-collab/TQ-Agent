"""DashScope OpenAI 兼容 Embedding 客户端。"""

from __future__ import annotations

from typing import Any

import requests

from app.core.config import Settings


class DashScopeEmbeddingClient:
    """调用 text-embedding-v4 生成稠密向量。

    参数说明：
        settings: 项目配置，提供 API Key、Base URL、模型名与向量维度。
        session: 可注入的 requests.Session，便于复用连接。
    """

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量生成向量，并校验数量与维度。

        参数说明：
            texts: 待向量化文本列表。
        返回：
            与输入顺序一致的 1024 维向量列表。
        """
        if not texts:
            return []
        if not self.settings.dashscope_api_key:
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
            response = self.session.post(
                endpoint,
                headers=headers,
                json={
                    "model": self.settings.dashscope_embedding_model,
                    "input": batch,
                },
                timeout=60,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Embedding 请求失败：HTTP {response.status_code} "
                    f"{response.text[:200]}"
                )
            vectors.extend(_parse_embedding_response(response.json(), len(batch)))

        expected_dim = self.settings.milvus_dense_dim
        for vector in vectors:
            if len(vector) != expected_dim:
                raise RuntimeError(
                    f"向量维度不匹配：模型返回 {len(vector)}，配置要求 {expected_dim}"
                )
        return vectors


def _parse_embedding_response(payload: dict[str, Any], expected_count: int) -> list[list[float]]:
    """解析 Embedding 响应并按 index 恢复输入顺序。"""
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise RuntimeError("Embedding 响应数量与输入不一致")
    ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
    return [[float(value) for value in item["embedding"]] for item in ordered]
