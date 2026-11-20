"""PgMilvusDataStore：PG 权威事实 + Milvus chunk 向量 + 对象存储图件的只读适配层。

接口对齐旧分支 LocalCaseDataStore（cases / get_case / get_cases / get_chunk /
get_case_chunks / search_case_chunks / get_case_embedding / get_case_images /
get_prior_warnings / health），内部全部走 rebuild 的 PG + Milvus + 对象存储，
让 matching / enrichment / selection 等纯逻辑文件可以直接复用。
"""
from __future__ import annotations

from datetime import date as date_type, datetime, timedelta
from typing import Any

from app.core.config import Settings
from app.services.query.evidence import load_image_evidence
from app.services.query.models import CaseEvidence, QueryFilters
from app.storage.minio.objects import presigned_get_url
from app.storage.postgres.image_repository import find_images_for_cases
from app.storage.postgres.query_repository import find_cases, load_cases_by_ids
from app.services.vector.hybrid import MilvusHybridRetriever

# 全量个例列表上限：结构化召回阶段需要拿到全部个例做三维打分，PG 个例库规模
# 较小（约 24 个），200 上限足够且不会撑爆内存。
MAX_LIST_LIMIT = 200


def _to_date(value: Any) -> date_type | None:
    """把 PG 返回的 date/datetime/字符串统一转为 date。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date_type):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date_type.fromisoformat(text[:10])
    except ValueError:
        return None


def _format_date_range(start: date_type | None, end: date_type | None) -> str:
    """把起止日期拼成 '2025年7月2-3日' 风格的范围文本，供时间维度打分与展示。"""
    if not start:
        return ""
    if end and end.year == start.year and end.month == start.month:
        if end.day == start.day:
            return f"{start.year}年{start.month}月{start.day}日"
        return f"{start.year}年{start.month}月{start.day}日-{end.day}日"
    if end:
        return (
            f"{start.year}年{start.month}月{start.day}日-"
            f"{end.year}年{end.month}月{end.day}日"
        )
    return f"{start.year}年{start.month}月{start.day}日"


def _diversity_source_key(case_code: str) -> str:
    """多样性来源 key：PG 无 source_pdf，用 case_code 的年份段（如 2025-07）。"""
    text = str(case_code or "").strip()
    if not text:
        return "unknown"
    # 取 case_code 前 4 位年份作为来源 key，同一年的个例视为同一"来源"，
    # 防止多样性选择把所有结果都压到同一年。
    return text[:4] if text[:4].isdigit() else text


class PgMilvusDataStore:
    """只读适配：PG 权威事实 + Milvus chunk/画像向量 + 对象存储图件。

    参数说明：
        settings: 项目配置。
        vector_retriever: MilvusHybridRetriever 实例（search_chunks / get_case_embedding）。
        embedding_client: DashScopeEmbeddingClient（提供模型名与可用性判断）。
        case_finder: PG find_cases 函数，可注入便于单元测试。
        case_loader: PG load_cases_by_ids 函数，可注入便于单元测试。
        image_finder: find_images_for_cases 函数，可注入便于单元测试。
        url_builder: presigned_get_url 函数，可注入便于单元测试。
        max_images: 单个个例最多返回的图件数。
    """

    def __init__(
        self,
        settings: Settings,
        vector_retriever: MilvusHybridRetriever,
        embedding_client: Any,
        case_finder: Any = find_cases,
        case_loader: Any = load_cases_by_ids,
        image_finder: Any = find_images_for_cases,
        url_builder: Any = presigned_get_url,
        max_images: int = 6,
    ):
        self.settings = settings
        self.vector_retriever = vector_retriever
        self.embedding_client = embedding_client
        self.case_finder = case_finder
        self.case_loader = case_loader
        self.image_finder = image_finder
        self.url_builder = url_builder
        self.max_images = max_images
        # 语义检索命中的 chunk 内容缓存，供 enrichment / 逐例提炼读取正文。
        self._chunk_cache: dict[str, dict[str, Any]] = {}

    # —— 与旧 LocalCaseDataStore 对齐的接口 ——
    @property
    def cases(self) -> list[dict[str, Any]]:
        """全量个例（空过滤条件），供 normalize_input 节点加载。"""
        return self.list_cases(QueryFilters(), limit=MAX_LIST_LIMIT)

    def list_cases(
        self,
        filters: QueryFilters,
        limit: int = MAX_LIST_LIMIT,
    ) -> list[dict[str, Any]]:
        """按结构化过滤条件列出个例，并转换为内部 case 形状。"""
        rows = self.case_finder(self.settings, filters, limit) or []
        return [self._pg_row_to_case(row) for row in rows]

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        """按 case_id 读取单个个例；不存在返回 None。"""
        items = self.get_cases([case_id])
        return items[0] if items else None

    def get_cases(self, case_ids: list[str]) -> list[dict[str, Any]]:
        """按 case_id 批量读取个例（保持输入顺序）。"""
        rows = self.case_loader(self.settings, [str(item) for item in case_ids]) or []
        return [self._pg_row_to_case(row) for row in rows]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        """读取已缓存的 chunk 内容；未检索到返回 None。"""
        return self._chunk_cache.get(str(chunk_id))

    def search_case_chunks(
        self,
        question: str,
        embedding: list[float],
        case_ids: list[str] | None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """在候选 case_ids 白名单内做 Milvus 混合召回，并缓存 chunk 内容。"""
        hits = self.vector_retriever.search_chunks(
            question,
            embedding,
            [str(item) for item in case_ids] if case_ids else None,
            top_k,
        ) or []
        chunks: list[dict[str, Any]] = []
        for hit in hits:
            item = {
                "chunk_id": str(hit.chunk_id),
                "case_id": str(hit.case_id),
                "case_code": str(hit.case_code),
                "source_pdf": _diversity_source_key(str(hit.case_code)),
                "chunk_no": int(hit.seq or 0),
                "content": str(hit.text or ""),
                "score": float(hit.score or 0.0),
            }
            chunks.append(item)
            self._chunk_cache[str(hit.chunk_id)] = item
        return chunks

    def get_case_chunks(self, case: dict[str, Any]) -> list[dict[str, Any]]:
        """返回该个例当前已缓存的全部 chunk（语义检索命中过的正文）。"""
        case_id = str(case.get("case_id") or "")
        return [
            item for item in self._chunk_cache.values()
            if str(item.get("case_id")) == case_id
        ]

    def get_case_embedding(self, case_id: str) -> list[float] | None:
        """读取个例画像向量；不存在或非法时返回 None。"""
        return self.vector_retriever.get_case_embedding(str(case_id))

    def get_case_images(
        self,
        case_ids: list[str],
        disasters: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """读取对象存储图件元数据并生成预签名 URL。"""
        try:
            cases = [
                CaseEvidence(
                    case_id=str(case_id), case_code="", title="",
                    start_date=None, end_date=None,
                )
                for case_id in case_ids
            ]
            warnings: list[str] = []
            images = load_image_evidence(
                self.settings,
                cases,
                tuple(disasters or []),
                warnings,
                self.image_finder,
                self.url_builder,
                limit or self.max_images,
            )
            return [
                {
                    "image_id": str(image.image_id),
                    "url": str(image.url),
                    "caption": str(image.caption or ""),
                    "page_no": 0,
                    "extraction_type": str(image.image_type or ""),
                    "case_id": image.case_id,
                }
                for image in images
            ]
        except Exception:
            # 图件读取失败不阻塞主流程，交给 warnings 兜底。
            return []

    def get_prior_warnings(
        self,
        case: dict[str, Any],
        case_start: date_type | None,
    ) -> list[dict[str, Any]]:
        """PG 预警优先：灾前窗口内（phase=prior 且 >= start-3天）的预警，按发布时间倒序。

        三阶段划分后仅把"灾前"预警作为历史参考；during/post/monthly 或超窗
        （早于 start - prior_window）的预警不再当作该过程的灾前预警。
        """
        records: list[dict[str, Any]] = []
        for warning in case.get("warnings") or []:
            raw_time = warning.get("issue_time")
            if isinstance(raw_time, datetime):
                issue_date = raw_time.date()
            else:
                issue_date = _to_date(raw_time)
            if issue_date is None:
                continue
            phase = str(warning.get("phase") or "")
            if case_start is not None:
                if phase == "prior":
                    # 灾前窗口：早于前窗的预警不属于本过程。
                    if issue_date < case_start - timedelta(days=3):
                        continue
                elif not phase:
                    # 无 phase（历史数据）兜底：仅保留前窗内且早于过程开始的预警。
                    if (
                        issue_date >= case_start
                        or issue_date < case_start - timedelta(days=3)
                    ):
                        continue
                else:
                    # during/post/monthly 不作为灾前参考。
                    continue
            elif phase and phase != "prior":
                continue
            records.append({
                "issue_date": issue_date.isoformat(),
                "text": str(warning.get("content") or warning.get("warning_type") or "")[:500],
                "warning_type": str(warning.get("warning_type") or ""),
                "level": str(warning.get("level") or ""),
                "source_chunk_id": "",
            })
        records.sort(key=lambda item: item["issue_date"], reverse=True)
        return records[:5]

    def health(self) -> dict[str, Any]:
        """数据源就绪状态：PG 个例数 / Milvus 配置 / Embedding 可用性。"""
        pg_count = 0
        try:
            pg_count = len(self.list_cases(QueryFilters(), limit=MAX_LIST_LIMIT))
        except Exception:
            pg_count = -1
        embedding_ok = False
        try:
            embedding_ok = bool(
                self.embedding_client
                and getattr(self.embedding_client, "is_available", lambda: False)()
            )
        except Exception:
            embedding_ok = False
        return {
            "pg_case_count": pg_count,
            "milvus_configured": bool(getattr(self.vector_retriever, "settings", None)),
            "embedding_available": embedding_ok,
        }

    @staticmethod
    def _pg_row_to_case(row: dict[str, Any]) -> dict[str, Any]:
        """把 PG 装载的个例行转换为内部 case 形状。

        PG 行字段：case_id / case_code / title / start_date / end_date /
        summary / disasters(list[{name,is_primary}]) / regions(list[str]) /
        metrics / warnings。
        """
        disasters = [
            str(item.get("name") or "")
            for item in (row.get("disasters") or [])
            if str(item.get("name") or "").strip()
        ]
        regions = [
            str(item) for item in (row.get("regions") or [])
            if str(item).strip()
        ]
        start = _to_date(row.get("start_date"))
        end = _to_date(row.get("end_date"))
        case_code = str(row.get("case_code") or "")
        return {
            "case_id": str(row["case_id"]),
            "case_code": case_code,
            "title": str(row.get("title") or ""),
            "date_range": _format_date_range(start, end),
            "start_date": start.isoformat() if start else "",
            "end_date": end.isoformat() if end else "",
            "disaster_types": disasters,
            "affected_areas": regions,
            "source_pdf": _diversity_source_key(case_code),
            "source_chunk_ids": [],
            "summary": str(row.get("summary") or ""),
            "warnings": list(row.get("warnings") or []),
            "metrics": list(row.get("metrics") or []),
        }