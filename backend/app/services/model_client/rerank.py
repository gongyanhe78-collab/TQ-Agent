"""DashScope qwen3-rerank 客户端。"""

from __future__ import annotations

import time
from dataclasses import replace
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
from app.services.query.models import ChunkEvidence


class DashScopeRerankClient:
    """调用 DashScope 原子重排序接口。

    参数说明：
        settings: 包含 API Key、模型、端点和超时的项目配置。
        session: 可注入的 requests Session，便于测试和连接复用。
    """

    def __init__(self, settings: Settings, session: requests.Session | None = None):
        self.settings = settings
        self.session = session or requests.Session()

    def is_available(self) -> bool:
        """返回当前配置是否具备调用重排序模型的最低条件。"""
        return bool(
            getattr(self.settings, "rerank_enabled", True)
            and getattr(self.settings, "dashscope_api_key", "").strip()
            and getattr(self.settings, "dashscope_rerank_model", "").strip()
            and getattr(self.settings, "dashscope_rerank_endpoint", "").strip()
        )

    def rerank(
        self,
        question: str,
        hits: list[ChunkEvidence],
        top_n: int,
    ) -> list[ChunkEvidence]:
        """按问题与文本块语义相关性重排候选。

        参数说明：
            question: 用户原始问题。
            hits: RRF 召回的文本块候选。
            top_n: 最多返回的文本块数。
        返回：
            按模型相关性降序排列并保留原始元数据的文本块。
        """
        if not hits or top_n <= 0:
            return []
        documents = [self._document(hit) for hit in hits]
        started = time.perf_counter()
        model = str(self.settings.dashscope_rerank_model)
        try:
            response = self.session.post(
                str(self.settings.dashscope_rerank_endpoint),
                headers=self._headers(),
                json={
                    "model": model,
                    "input": {"query": question, "documents": documents},
                    "parameters": {"return_documents": False, "top_n": top_n},
                },
                timeout=self._timeout(),
            )
            self._raise_for_status(response)
            ranked = self._parse_response(response.json(), hits, top_n)
        except Exception:
            record_model_status("rerank", model, "error")
            record_model_duration("rerank", model, time.perf_counter() - started)
            collector = current_usage_collector()
            if collector is not None:
                collector.record(
                    model=model,
                    kind="rerank",
                    input_tokens=estimate_tokens(question + "".join(documents)),
                    output_tokens=0,
                    token_source="estimate",
                    duration_seconds=time.perf_counter() - started,
                    status="error",
                )
            raise
        record_model_call("rerank")
        record_model_status("rerank", model, "success")
        record_model_duration("rerank", model, time.perf_counter() - started)
        collector = current_usage_collector()
        if collector is not None:
            collector.record(
                model=model,
                kind="rerank",
                input_tokens=estimate_tokens(question + "".join(documents)),
                output_tokens=0,
                token_source="estimate",
                duration_seconds=time.perf_counter() - started,
                status="success",
            )
        return ranked

    @staticmethod
    def _document(hit: ChunkEvidence) -> str:
        """把标题与正文组合成同时适合短块和长块的重排文档。"""
        return f"标题：{hit.title}\n内容：{hit.text}".strip()

    def _headers(self) -> dict[str, str]:
        """构造 DashScope 鉴权与内容类型请求头。"""
        return {
            "Authorization": f"Bearer {self.settings.dashscope_api_key}",
            "Content-Type": "application/json",
        }

    def _timeout(self) -> float:
        """返回重排序接口独立超时，避免复用对话模型的长读超时。"""
        return float(getattr(self.settings, "rerank_timeout_seconds", 60.0))

    @staticmethod
    def _raise_for_status(response: requests.Response) -> None:
        """把非 2xx 响应转换为带有限正文的异常。"""
        if response.status_code >= 400:
            raise RuntimeError(
                f"Rerank 请求失败：HTTP {response.status_code} {response.text[:300]}"
            )

    @staticmethod
    def _parse_response(
        payload: dict[str, Any],
        hits: list[ChunkEvidence],
        top_n: int,
    ) -> list[ChunkEvidence]:
        """校验响应索引并写回 relevance_score。"""
        raw_results = (payload.get("output") or {}).get("results") or []
        ranked: list[tuple[float, int, ChunkEvidence]] = []
        for item in raw_results:
            try:
                index = int(item["index"])
                score = float(item["relevance_score"])
            except (KeyError, TypeError, ValueError):
                continue
            if 0 <= index < len(hits):
                ranked.append((score, index, replace(hits[index], score=score)))
        if not ranked:
            raise RuntimeError("Rerank 响应缺少有效结果")
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in ranked[:top_n]]
