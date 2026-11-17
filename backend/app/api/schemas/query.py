"""查询接口请求模型。"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from app.services.query.models import MetricFilter, QueryFilters


class MetricFilterRequest(BaseModel):
    """指标阈值过滤请求。

    参数说明：
        code: 指标字典 code。
        min_value/max_value: 可选的闭区间边界。
    """

    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=1,
        max_length=64,
        examples=["temp_max"],
        description="指标字典 code（如 temp_max / wind_gust_max_speed）。",
    )
    min_value: float | None = None
    max_value: float | None = None


class QueryFiltersRequest(BaseModel):
    """API 显式结构化过滤条件。

    字段留空（null/空列表）时，由问题文本自动推断；显式值优先、文本补缺。
    示例显式给出空值，避免 Swagger 自动填充占位示例（如 1900/当前日期）。
    """

    model_config = ConfigDict(extra="forbid")

    disasters: list[str] = Field(
        default_factory=list,
        examples=[[]],
        description="标准灾种列表，留空则由问题文本推断。",
    )
    regions: list[str] = Field(
        default_factory=list,
        examples=[[]],
        description="区域或别名列表，留空则由问题文本推断。",
    )
    year: int | None = Field(
        default=None,
        ge=1900,
        le=2100,
        examples=[None],
        description="年份，留空则由问题文本推断。",
    )
    start_date: date | None = Field(
        default=None,
        examples=[None],
        description="起始日期（含），留空则由问题文本推断。",
    )
    end_date: date | None = Field(
        default=None,
        examples=[None],
        description="结束日期（含），留空则由问题文本推断。",
    )
    start_month_day: int | None = Field(
        default=None, ge=101, le=1231, examples=[None]
    )
    end_month_day: int | None = Field(
        default=None, ge=101, le=1231, examples=[None]
    )
    primary_disaster_only: bool = False
    metrics: list[MetricFilterRequest] = Field(
        default_factory=list,
        examples=[[]],
        description="指标阈值过滤列表，留空则由问题文本推断。",
    )

    def to_domain(self) -> QueryFilters:
        """转换为服务层冻结数据模型。"""
        return QueryFilters(
            disasters=tuple(self.disasters),
            regions=tuple(self.regions),
            year=self.year,
            start_date=self.start_date,
            end_date=self.end_date,
            start_month_day=self.start_month_day,
            end_month_day=self.end_month_day,
            primary_disaster_only=self.primary_disaster_only,
            metrics=tuple(
                MetricFilter(
                    code=item.code,
                    min_value=item.min_value,
                    max_value=item.max_value,
                )
                for item in self.metrics
            ),
        )


class QueryRequest(BaseModel):
    """问答请求。

    参数说明：
        question: 用户自然语言问题。
        top_k: 文本证据候选数。
        filters: 可选显式结构化条件；存在时覆盖文本推断。
    """

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: QueryFiltersRequest | None = None
    session_id: str | None = Field(
        default=None,
        max_length=64,
        examples=[None],
        description="会话编号；为空时后端自动创建新会话并在 done 事件回传。",
    )
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="可选幂等键；同一用户重复提交时直接返回首次结果。",
    )
    regenerate_from_message_id: int | None = Field(
        default=None,
        ge=1,
        examples=[None],
        description="重新生成：目标助手消息编号；后端找回原问题并排除旧回答。",
    )
    regeneration_instruction: str = Field(
        default="",
        max_length=500,
        examples=[""],
        description="重新生成附加指令（可选，仅约束本次生成）。",
    )
