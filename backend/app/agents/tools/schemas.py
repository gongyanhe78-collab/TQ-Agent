"""确定性工具参数契约：Pydantic schema + 契约枚举 + 工具描述。

模型永远不直接生成 SQL / 表达式，只输出语义槽位，由执行器编译成安全查询。
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, field_validator

from app.domain.taxonomy import (
    AREA_ALIASES,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
)

# 契约枚举：模型只能选，不能造（对齐 domain/taxonomy.py）。
METRIC_CONTRACT: tuple[str, ...] = tuple(sorted(METRIC_DEFINITIONS.keys()))
DISASTER_CONTRACT: tuple[str, ...] = tuple(STANDARD_DISASTER_TYPES)
REGION_CONTRACT: tuple[str, ...] = tuple(
    dict.fromkeys(
        (*SHANXI_CITIES, *PROVINCE_ALIASES, *AREA_ALIASES.keys(), "山西")
    )
)


class PgSearchParams(BaseModel):
    """pg_find_cases 工具参数：结构化过滤条件。

    参数说明：
        disasters: 标准灾种，取自 DISASTER_CONTRACT。
        regions: 区域或别名（山西/晋北/运城…）。
        year: 四位数年份。
        start_date/end_date: 闭区间日期（YYYY-MM-DD）。
        metrics: 指标 code，取自 METRIC_CONTRACT。
        limit: 最大返回个例数。
    """

    disasters: list[str] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1900, le=2100)
    start_date: date | None = None
    end_date: date | None = None
    metrics: list[str] = Field(default_factory=list)
    case_ids: list[str] | None = Field(
        default=None,
        description="个例白名单；非空时忽略其他过滤条件，只按白名单返回",
    )
    limit: int = Field(default=30, ge=1, le=100)

    @field_validator("disasters")
    @classmethod
    def validate_disasters(cls, value: list[str]) -> list[str]:
        """校验灾种必须来自契约枚举。"""
        invalid = [item for item in value if item not in DISASTER_CONTRACT]
        if invalid:
            raise ValueError(
                f"灾种 {invalid} 不在契约枚举内，请从 {list(DISASTER_CONTRACT)} 选择"
            )
        return value

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, value: list[str]) -> list[str]:
        """校验指标必须来自契约枚举。"""
        invalid = [item for item in value if item not in METRIC_CONTRACT]
        if invalid:
            raise ValueError(
                f"指标 {invalid} 不在契约枚举内，请从 {list(METRIC_CONTRACT)} 选择"
            )
        return value


class PgCountParams(BaseModel):
    """pg_count_cases 工具参数：受约束的聚合/计数查询条件。

    参数说明：
        disasters: 标准灾种，取自 DISASTER_CONTRACT。
        regions: 区域或别名（山西/晋北/运城…）。
        year: 四位数年份。
        start_date/end_date: 闭区间日期（YYYY-MM-DD）。
        metrics: 指标 code，取自 METRIC_CONTRACT。
        group_by: 分组维度枚举，可选 disaster/month/region/year。
        limit: 最多返回的分组数。
    """

    disasters: list[str] = Field(default_factory=list)
    regions: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1900, le=2100)
    start_date: date | None = None
    end_date: date | None = None
    metrics: list[str] = Field(default_factory=list)
    group_by: list[str] = Field(default_factory=list)
    limit: int = Field(default=100, ge=1, le=500)

    @field_validator("disasters")
    @classmethod
    def validate_disasters(cls, value: list[str]) -> list[str]:
        """校验灾种必须来自契约枚举。"""
        invalid = [item for item in value if item not in DISASTER_CONTRACT]
        if invalid:
            raise ValueError(
                f"灾种 {invalid} 不在契约枚举内，请从 {list(DISASTER_CONTRACT)} 选择"
            )
        return value

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, value: list[str]) -> list[str]:
        """校验指标必须来自契约枚举。"""
        invalid = [item for item in value if item not in METRIC_CONTRACT]
        if invalid:
            raise ValueError(
                f"指标 {invalid} 不在契约枚举内，请从 {list(METRIC_CONTRACT)} 选择"
            )
        return value

    @field_validator("group_by")
    @classmethod
    def validate_group_by(cls, value: list[str]) -> list[str]:
        """校验分组维度必须来自受约束枚举（模型只能选，不能造）。"""
        allowed = ("disaster", "month", "region", "year")
        invalid = [item for item in value if item not in allowed]
        if invalid:
            raise ValueError(
                f"group_by {invalid} 不在受约束枚举内，请从 {list(allowed)} 选择"
            )
        return value


class MilvusSearchParams(BaseModel):
    """milvus_search_chunks 工具参数。

    参数说明：
        question: 用于 BM25 稀疏检索与 rerank 的查询文本。
        embedding: 问题稠密向量（由 embedding 客户端生成）。
        case_ids: PostgreSQL 已定位的个例白名单；None 表示全库检索。
        top_k: 最终返回文本块数。
    """

    question: str = Field(min_length=1, max_length=2000)
    embedding: list[float] = Field(default_factory=list)
    case_ids: list[str] | None = None
    top_k: int = Field(default=10, ge=1, le=50)


class ObjectLookupParams(BaseModel):
    """object_lookup_images 工具参数。

    参数说明：
        case_ids: 目标个例标识列表。
        disasters: 灾种筛选（可选，收紧图片-灾种映射）。
        max_images: 最大返回图件数。
    """

    case_ids: list[str] = Field(min_length=1)
    disasters: list[str] = Field(default_factory=list)
    max_images: int = Field(default=8, ge=1, le=30)


# 工具描述：暴露给子 Agent（LLM）选择与调用时阅读，写清适用/不适用场景。
TOOL_DESCRIPTIONS: dict[str, str] = {
    "pg_find_cases": (
        "按灾种/区域/年份/日期/指标阈值过滤 PostgreSQL 个例表并装载权威事实"
        "（灾种、区域、指标含 location、预警）。"
        "适用：统计、汇总、数值类问题（如“XX 过程最大降水量多少”“7 月有几次暴雨”）。"
        "不适用：需要原文站点细节/成因/环流表述的问题（应先用本工具定位个例，"
        "再由 milvus_search_chunks 拿原文）。"
        "参数必须使用契约枚举（disasters/metrics），不要自行发明指标名或灾种名。"
        "disasters/regions/metrics 均为可选参数：用户未提及灾种/区域/指标时保持为空，"
        "空列表表示不按该维度过滤（统计全部）；禁止自行枚举。"
        "参数 case_ids 为个例白名单：非空时忽略日期/灾种等条件，只按白名单返回；"
        "跨轮指代场景（用户指代上一轮个例）必须使用。"
        "返回的每个个例(case)含 warnings 预警列表（issue_time/warning_type/level/area_text/content/phase），"
        "查询“预警/预警是否准确/灾前灾后预警”时必须用 pg_find_cases 加载目标个例后再回答。"
    ),
    "milvus_search_chunks": (
        "在文本块向量库中做稠密+稀疏混合检索（RRF 融合 + rerank）。"
        "适用：需要原文细节/站点/最大值地点/成因/环流表述的问题（如“最大值出现在哪里”）。"
        "不适用：只需要统计数字的问题（应先用 pg_find_cases，避免浪费成本）。"
        "参数 case_ids 为 PostgreSQL 已定位的个例白名单，可显著提升精度。"
        "返回 chunks 列表，含 title/text/score/case_id。"
    ),
    "pg_count_cases": (
        "按灾种/区域/年份/日期/指标过滤 PostgreSQL 个例表并统计数量（COUNT/GROUP BY）。"
        "适用：统计/汇总类问题，如“XX 月发生了几次暴雨”“哪种灾种最多”“某区域多少次过程”。"
        "返回 total（总次数）+ groups（按灾种/月份/区域/年份分组计数）+ case_ids（命中的个例清单）。"
        "参数必须使用契约枚举（disasters/metrics）与受约束 group_by 枚举，不要自行发明。"
        "disasters/regions/metrics 均为可选参数：用户未提及灾种/区域/指标时保持为空，"
        "空列表表示不按该维度过滤（统计全部）；禁止自行枚举。"
        "反例：统计某月全部灾害次数（不限定灾种）→ disasters=[]，不要自行枚举灾种。"
        "正例：统计某月暴雨次数 → disasters=[\"暴雨\"]。"
        "完备性对照：当传了 disasters 时，额外返回 window_total（该时间窗内去掉灾种过滤的总数）、"
        "window_case_ids（该时间窗内全量个例清单）与 suggested_missing_disasters（时间窗内存在但未请求的灾种）。"
        "若 window_total > total，说明灾种条件有遗漏，请按 suggested_missing_disasters 补全后重新统计。"
        "不适用：需要原文站点细节/成因/环流表述的问题（应先用本工具计数定位，"
        "再由 milvus_search_chunks 拿原文）。"
    ),
    "object_lookup_images": (
        "按个例与灾种读取图件元数据并生成短期访问 URL（SeaweedFS 对象存储）。"
        "适用：问题涉及图件/快照/图片证据时。"
        "不适用：纯数值问题无需图件。返回 images 列表，含 url/caption/image_type。"
    ),
}
