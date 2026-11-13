"""运行期检索编排：PG 白名单、Milvus 混合召回与对象存储证据融合。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.core.config import Settings
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.query.evidence import (
    case_scores,
    load_image_evidence,
    to_case_evidence,
)
from app.services.query.intent import parse_query_intent
from app.services.query.models import (
    CaseEvidence,
    ImageEvidence,
    QueryFilters,
    RetrievalResult,
)
from app.services.vector.hybrid import MilvusHybridRetriever
from app.storage.minio.objects import presigned_get_url
from app.storage.postgres.image_repository import find_images_for_cases
from app.storage.postgres.query_repository import find_cases, load_cases_by_ids


class QueryRetrievalService:
    """执行结构化过滤、向量召回和证据装载。

    参数说明：
        settings: 项目配置。
        embedding_client: 查询向量客户端。
        vector_retriever: Milvus 稠密/稀疏混合检索器。
        case_finder: PostgreSQL 结构化个例查询函数。
        case_loader: 按个例白名单装载完整事实的函数。
        image_finder: 按个例与灾种读取图件元数据的函数。
        url_builder: 图件预签名 URL 生成函数。
        max_images: 单次回答最多返回图件数。
    """

    def __init__(
        self,
        settings: Settings,
        embedding_client: DashScopeEmbeddingClient,
        vector_retriever: MilvusHybridRetriever,
        case_finder: Callable[..., list[dict[str, Any]]] = find_cases,
        case_loader: Callable[..., list[dict[str, Any]]] = load_cases_by_ids,
        image_finder: Callable[..., list[dict[str, Any]]] = find_images_for_cases,
        url_builder: Callable[..., str] = presigned_get_url,
        max_images: int = 8,
        reranker: DashScopeRerankClient | None = None,
    ):
        self.settings = settings
        self.embedding_client = embedding_client
        self.vector_retriever = vector_retriever
        self.case_finder = case_finder
        self.case_loader = case_loader
        self.image_finder = image_finder
        self.url_builder = url_builder
        self.max_images = max(1, max_images)
        self.reranker = reranker

    def retrieve(
        self,
        question: str,
        filters: QueryFilters | None = None,
        top_k: int = 10,
    ) -> RetrievalResult:
        """检索回答所需的个例、文本块与图件。

        参数说明：
            question: 用户问题。
            filters: API 显式结构化条件；为空时从问题确定性解析。
            top_k: 文本证据候选数。
        返回：
            带统一过滤条件、证据和可解释降级告警的检索结果。
        """
        intent = parse_query_intent(question, explicit_filters=filters, top_k=top_k)
        query_filters = intent.filters
        warnings: list[str] = []
        structured_cases: list[dict[str, Any]] = []
        if has_structured_filters(query_filters):
            structured_cases = self.case_finder(
                self.settings,
                query_filters,
                limit=max(30, top_k),
            )
            if not structured_cases:
                # 结构化过滤未命中时不再短路：区域/灾种/日期解析过严会导致
                # PG 查不到，但目标内容可能仍在 Milvus 原文里，降级为全库文本检索。
                warnings.append("结构化条件未命中任何个例，降级为全库文本检索")

        if intent.route == "structured_cases":
            # 结构化路由也补充 Milvus 文本块：PG 指标常缺原文细节（站点、
            # 预警期数、环流成因等），带回文本块让合成阶段可读原文。
            return self._retrieve_structured_with_text(
                question,
                query_filters,
                structured_cases,
                top_k,
                warnings,
            )

        if intent.route == "similar_cases":
            return self._retrieve_similar_cases(
                question,
                query_filters,
                structured_cases,
                top_k,
                warnings,
            )

        case_ids = [str(item["case_id"]) for item in structured_cases] or None
        try:
            embedding = self.embedding_client.embed_query(question)
        except Exception as exc:
            warnings.append(f"向量服务不可用，已降级为结构化检索：{type(exc).__name__}")
            cases = to_case_evidence(structured_cases, {})
            images = self._load_images(cases, query_filters, warnings)
            return RetrievalResult(
                question=question,
                route=intent.route,
                filters=query_filters.to_dict(),
                cases=cases,
                images=images,
                warnings=warnings,
            )

        return self._retrieve_hybrid_chunks(
            question,
            query_filters,
            case_ids,
            embedding,
            structured_cases,
            top_k,
            warnings,
        )

    def _retrieve_similar_cases(
        self,
        question: str,
        filters: QueryFilters,
        structured_cases: list[dict[str, Any]],
        top_k: int,
        warnings: list[str],
    ) -> RetrievalResult:
        """召回相似个例并在 PG 中补齐权威事实。"""
        reference_cases = to_case_evidence(structured_cases, {})
        embedding = self._reference_embedding(structured_cases, warnings)
        if embedding is None:
            try:
                embedding = self.embedding_client.embed_query(question)
            except Exception as exc:
                warnings.append(f"向量服务不可用，无法召回相似个例：{type(exc).__name__}")
                images = self._load_images(reference_cases, filters, warnings)
                return RetrievalResult(
                    question=question,
                    route="similar_cases",
                    filters=filters.to_dict(),
                    reference_cases=reference_cases,
                    images=images,
                    warnings=warnings,
                )
        try:
            similar = self.vector_retriever.search_cases(
                embedding,
                case_ids=None,
                top_k=top_k + len(structured_cases),
            )
            # 精确日期命中的是参照个例，不能作为“相似个例”返回。
            reference_ids = {item.case_id for item in reference_cases}
            scores = {
                item.case_id: item.score
                for item in similar
                if item.case_id not in reference_ids
            }
            scores = dict(list(scores.items())[:top_k])
            rows = self.case_loader(self.settings, list(scores)) if scores else []
        except Exception as exc:
            warnings.append(f"相似个例向量检索失败：{type(exc).__name__}")
            rows = []
            scores = {}
        if not rows:
            warnings.append("相似个例向量无命中")
        cases = to_case_evidence(rows, scores)
        images = self._load_images(reference_cases + cases, filters, warnings)
        return RetrievalResult(
            question=question,
            route="similar_cases",
            filters=filters.to_dict(),
            reference_cases=reference_cases,
            cases=cases,
            images=images,
            warnings=warnings,
        )

    def _reference_embedding(
        self,
        structured_cases: list[dict[str, Any]],
        warnings: list[str],
    ) -> list[float] | None:
        """读取唯一参照个例的画像向量；条件不唯一时回退到问题向量。"""
        if len(structured_cases) != 1:
            return None
        getter = getattr(self.vector_retriever, "get_case_embedding", None)
        if not callable(getter):
            return None
        case_id = str(structured_cases[0].get("case_id") or "")
        try:
            vector = getter(case_id)
        except Exception as exc:
            warnings.append(f"参照个例画像向量读取失败：{type(exc).__name__}")
            return None
        if not vector:
            warnings.append("参照个例画像向量不存在，已回退到问题向量")
            return None
        return vector

    def _retrieve_structured_with_text(
        self,
        question: str,
        filters: QueryFilters,
        structured_cases: list[dict[str, Any]],
        top_k: int,
        warnings: list[str],
    ) -> RetrievalResult:
        """结构化路由补充 Milvus 文本块。

        参数说明：
            question: 用户问题。
            filters: 结构化过滤条件。
            structured_cases: PG 命中的权威个例（可能为空）。
            top_k: 文本候选数。
            warnings: 告警收集列表。
        返回：
            route=structured_cases；cases 以 PG 命中为准，chunks 为文本细节补充。
        """
        cases = to_case_evidence(structured_cases, {})
        try:
            embedding = self.embedding_client.embed_query(question)
        except Exception as exc:
            warnings.append(f"向量服务不可用，结构化路由无文本补充：{type(exc).__name__}")
            images = self._load_images(cases, filters, warnings)
            return RetrievalResult(
                question=question,
                route="structured_cases",
                filters=filters.to_dict(),
                cases=cases,
                images=images,
                warnings=warnings,
            )
        case_ids = [str(item["case_id"]) for item in structured_cases] or None
        use_rerank = bool(
            self.reranker is not None
            and getattr(self.settings, "rerank_enabled", True)
            and self.reranker.is_available()
        )
        candidate_top_k = (
            max(top_k, self.settings.rerank_candidate_top_k)
            if use_rerank
            else top_k
        )
        try:
            chunks = self.vector_retriever.search_chunks(
                question,
                embedding,
                case_ids=case_ids,
                top_k=candidate_top_k,
            )
        except Exception as exc:
            chunks = []
            warnings.append(f"Milvus 混合检索失败：{type(exc).__name__}")
        if use_rerank and chunks:
            try:
                chunks = self.reranker.rerank(question, chunks, top_n=top_k)
            except Exception as exc:
                chunks = chunks[:top_k]
                warnings.append(
                    f"rerank 不可用，已回退到 RRF 排序：{type(exc).__name__}"
                )
        images = self._load_images(cases, filters, warnings)
        return RetrievalResult(
            question=question,
            route="structured_cases",
            filters=filters.to_dict(),
            cases=cases,
            chunks=chunks,
            images=images,
            warnings=warnings,
        )

    def _retrieve_hybrid_chunks(
        self,
        question: str,
        filters: QueryFilters,
        case_ids: list[str] | None,
        embedding: list[float],
        structured_cases: list[dict[str, Any]],
        top_k: int,
        warnings: list[str],
    ) -> RetrievalResult:
        """召回文本块，再按 case_id 装载个例事实与图件。"""
        use_rerank = bool(
            self.reranker is not None
            and getattr(self.settings, "rerank_enabled", True)
            and self.reranker.is_available()
        )
        candidate_top_k = (
            max(top_k, self.settings.rerank_candidate_top_k)
            if use_rerank
            else top_k
        )
        try:
            chunks = self.vector_retriever.search_chunks(
                question,
                embedding,
                case_ids=case_ids,
                top_k=candidate_top_k,
            )
        except Exception as exc:
            chunks = []
            warnings.append(f"Milvus 混合检索失败：{type(exc).__name__}")
        if use_rerank and chunks:
            try:
                chunks = self.reranker.rerank(question, chunks, top_n=top_k)
            except Exception as exc:
                chunks = chunks[:top_k]
                warnings.append(
                    f"rerank 不可用，已回退到 RRF 排序：{type(exc).__name__}"
                )
        ordered_case_ids = list(dict.fromkeys(chunk.case_id for chunk in chunks))
        rows = self.case_loader(self.settings, ordered_case_ids) if ordered_case_ids else []
        if not rows:
            rows = structured_cases
            if rows:
                warnings.append("向量结果无可用个例事实，已返回结构化候选")
        cases = to_case_evidence(rows, case_scores(chunks))
        images = self._load_images(cases, filters, warnings)
        return RetrievalResult(
            question=question,
            route="hybrid",
            filters=filters.to_dict(),
            cases=cases,
            chunks=chunks,
            images=images,
            warnings=warnings,
        )

    def _load_images(
        self,
        cases: list[CaseEvidence],
        filters: QueryFilters,
        warnings: list[str],
    ) -> list[ImageEvidence]:
        """读取图件元数据并生成短期访问 URL。"""
        return load_image_evidence(
            self.settings,
            cases,
            filters.disasters,
            warnings,
            self.image_finder,
            self.url_builder,
            self.max_images,
        )


def has_structured_filters(filters: QueryFilters) -> bool:
    """判断是否存在必须进入 PostgreSQL 的结构化条件。"""
    return bool(
        filters.disasters
        or filters.regions
        or filters.year
        or filters.start_date
        or filters.end_date
        or (filters.start_month_day is not None and filters.end_month_day is not None)
        or filters.metrics
    )
