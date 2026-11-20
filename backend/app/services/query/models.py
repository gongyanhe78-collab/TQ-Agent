"""查询、检索证据与回答上下文的稳定数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass(frozen=True)
class MetricFilter:
    """一个结构化指标过滤条件。

    参数说明：
        code: 指标字典 code，如 wind_gust_max_speed。
        min_value: 允许的最小值，包含边界。
        max_value: 允许的最大值，包含边界。
    """

    code: str
    min_value: float | None = None
    max_value: float | None = None


@dataclass(frozen=True)
class QueryFilters:
    """PostgreSQL 结构化过滤条件。

    参数说明：
        disasters: 灾种名称，查询时按灾种家族展开。
        regions: 区域名称，查询时按区域别名展开。
        year: 年份过滤。
        start_date/end_date: 闭区间时间窗。
        start_month_day/end_month_day: 无年份时使用的月日闭区间，格式为 MMDD。
        primary_disaster_only: 是否只匹配主灾种。
        metrics: 指标阈值条件，多个条件之间为 AND。
    """

    disasters: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    year: int | None = None
    start_date: date | None = None
    end_date: date | None = None
    start_month_day: int | None = None
    end_month_day: int | None = None
    primary_disaster_only: bool = False
    metrics: tuple[MetricFilter, ...] = ()

    @property
    def metric_codes(self) -> tuple[str, ...]:
        """返回去重后的指标 code，便于兼容旧调用方。"""
        return tuple(dict.fromkeys(item.code for item in self.metrics))

    def to_dict(self) -> dict[str, Any]:
        """转换为 API 可直接序列化的字典。"""
        return {
            "disasters": list(self.disasters),
            "regions": list(self.regions),
            "year": self.year,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "start_month_day": self.start_month_day,
            "end_month_day": self.end_month_day,
            "primary_disaster_only": self.primary_disaster_only,
            "metrics": [
                {
                    "code": item.code,
                    "min_value": item.min_value,
                    "max_value": item.max_value,
                }
                for item in self.metrics
            ],
        }


@dataclass(frozen=True)
class QueryIntent:
    """问题解析后的检索意图。

    参数说明：
        question: 原始问题。
        filters: 结构化过滤条件。
        route: 检索路由，支持 hybrid、similar_cases、structured_cases。
        top_k: 期望候选证据数。
        location_question: 问题是否含地点问句（哪个市/哪里/哪个站），
            命中时作为升级 Milvus 文本检索的信号。
        metric_codes: 归一化后的指标 code 列表（含别名映射）。
        comparison_filters: 比较/多目标问题的第二时间窗（如“1月与7月比”
            中的 7 月窗）；无比较语义或无法确定第二窗时为 None。
        multi_target: 问题是否含比较语义（跟…比/有什么不同/差别/区别），
            需要把查询拆成多个目标分别统计后再对比。
    """

    question: str
    filters: QueryFilters = field(default_factory=QueryFilters)
    route: str = "hybrid"
    top_k: int = 10
    location_question: bool = False
    location_level: str = ""
    count_question: bool = False
    group_by: tuple[str, ...] = ()
    metric_codes: tuple[str, ...] = ()
    comparison_filters: QueryFilters | None = None
    multi_target: bool = False
    # P3 短期记忆：跨轮指代（如「这8次/上述个例」）命中时置 True，
    # 并把上一轮可用个例引用带入本轮规划（memory_case_refs）。
    cross_turn_ref: bool = False
    memory_case_refs: tuple[dict, ...] = ()


@dataclass(frozen=True)
class MetricEvidence:
    """PostgreSQL 中一个个例指标事实。

    参数说明：
        code/name/unit: 指标编码、中文名与单位。
        value/min_value/max_value: 单值或区间值。
        scale/threshold/stat_count: 等级、阈值和命中站点数等补充信息。
        location/occurred_on/stat_scope: 指标发生地点、日期与统计范围。
        source_text: 支撑该指标的原文片段。
    """

    code: str
    name: str
    unit: str
    value: float | None = None
    min_value: float | None = None
    max_value: float | None = None
    scale: str = ""
    threshold: float | None = None
    stat_count: int | None = None
    location: str = ""
    occurred_on: date | None = None
    stat_scope: str = ""
    source_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的指标证据。"""
        return {
            "code": self.code,
            "name": self.name,
            "unit": self.unit,
            "value": self.value,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "scale": self.scale,
            "threshold": self.threshold,
            "stat_count": self.stat_count,
            "location": self.location,
            "occurred_on": self.occurred_on.isoformat() if self.occurred_on else None,
            "stat_scope": self.stat_scope,
            "source_text": self.source_text,
        }


@dataclass(frozen=True)
class WarningEvidence:
    """与个例关联的预警事实。

    参数说明：
        warning_id: 预警唯一标识。
        issue_time: 发布时间。
        warning_type/level: 预警类型与等级。
        area_text/content: 影响区域与预警正文。
        relation/confidence: 与个例的关联类型及置信度。
        phase: 三阶段划分：prior（灾前）/during（灾中）/post（灾后）/monthly（月度兜底）。
    """

    warning_id: str
    issue_time: str
    warning_type: str
    level: str
    area_text: str
    content: str
    relation: str = ""
    phase: str = ""
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的预警证据。"""
        return {
            "warning_id": self.warning_id,
            "issue_time": self.issue_time,
            "warning_type": self.warning_type,
            "level": self.level,
            "area_text": self.area_text,
            "content": self.content,
            "relation": self.relation,
            "phase": self.phase,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class CaseEvidence:
    """可用于回答与证据展示的个例摘要。"""

    case_id: str
    case_code: str
    title: str
    start_date: date | None
    end_date: date | None
    disasters: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    score: float | None = None
    metrics: tuple[MetricEvidence, ...] = ()
    warnings: tuple[WarningEvidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的个例证据。"""
        return {
            "case_id": self.case_id,
            "case_code": self.case_code,
            "title": self.title,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "disasters": list(self.disasters),
            "regions": list(self.regions),
            "score": self.score,
            "metrics": [item.to_dict() for item in self.metrics],
            "warnings": [item.to_dict() for item in self.warnings],
        }


@dataclass(frozen=True)
class ChunkEvidence:
    """Milvus 召回的文本证据。"""

    chunk_id: str
    case_id: str
    case_code: str
    chunk_type: str
    title: str
    text: str
    score: float
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的文本证据。"""
        return {
            "chunk_id": self.chunk_id,
            "case_id": self.case_id,
            "case_code": self.case_code,
            "chunk_type": self.chunk_type,
            "title": self.title,
            "text": self.text,
            "score": self.score,
            "seq": self.seq,
        }


@dataclass(frozen=True)
class CountGroup:
    """一个分组维度的计数结果。

    参数说明：
        key: 分组名（灾种名/月份数字/区域名/年份）。
        count: 该分组命中的个例数。
        dimension: 分组维度（disaster/month/region/year）。
    """

    key: str
    count: int
    dimension: str

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的分组计数。"""
        return {"key": self.key, "count": self.count, "dimension": self.dimension}


@dataclass(frozen=True)
class CountEvidence:
    """一次受约束聚合查询的计数结果（确定性 COUNT/GROUP BY）。

    参数说明：
        total: 命中的总个例数。
        case_ids: 命中的个例标识列表（供 Milvus 白名单复用）。
        groups: 按维度分组后的计数列表。
    """

    total: int
    case_ids: list[str] = field(default_factory=list)
    groups: list[CountGroup] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的计数证据。"""
        return {
            "total": self.total,
            "case_ids": list(self.case_ids),
            "groups": [item.to_dict() for item in self.groups],
        }


@dataclass(frozen=True)
class ImageEvidence:
    """一图件及其可直接访问的短期 URL。"""

    image_id: str
    case_id: str | None
    image_type: str
    caption: str
    object_bucket: str
    object_key: str
    disasters: tuple[str, ...]
    url: str

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的图件证据。"""
        return {
            "image_id": self.image_id,
            "case_id": self.case_id,
            "image_type": self.image_type,
            "caption": self.caption,
            "bucket": self.object_bucket,
            "object_key": self.object_key,
            "disasters": list(self.disasters),
            "url": self.url,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """一次查询的完整检索结果。

    参数说明：
        reference_cases: 相似个例查询中作为比较基准的个例，不属于候选结果。
    """

    question: str
    route: str
    filters: dict[str, Any]
    reference_cases: list[CaseEvidence] = field(default_factory=list)
    cases: list[CaseEvidence] = field(default_factory=list)
    chunks: list[ChunkEvidence] = field(default_factory=list)
    images: list[ImageEvidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: CountEvidence | None = None
    delegation_replies: list[dict[str, Any]] = field(default_factory=list)
    matched_cases: list[dict[str, Any]] = field(default_factory=list)
    forecast_summary: dict[str, Any] = field(default_factory=dict)
    forecast_tips: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        """是否至少存在个例或文本证据。"""
        return bool(self.reference_cases or self.cases or self.chunks)

    def to_dict(self) -> dict[str, Any]:
        """转换为 API 响应字典。"""
        return {
            "question": self.question,
            "route": self.route,
            "filters": self.filters,
            "reference_cases": [item.to_dict() for item in self.reference_cases],
            "cases": [item.to_dict() for item in self.cases],
            "chunks": [item.to_dict() for item in self.chunks],
            "images": [item.to_dict() for item in self.images],
            "warnings": list(self.warnings),
            "counts": self.counts.to_dict() if self.counts else None,
            "delegation_replies": list(self.delegation_replies),
            "matched_cases": list(self.matched_cases),
            "forecast_summary": dict(self.forecast_summary),
            "forecast_tips": list(self.forecast_tips),
        }
