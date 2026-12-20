"""相似个例智能匹配体的数据协议（rebuild 版）。

与旧分支差异：
- 移除可配置 top_n：固定返回相似度最高的 3 个（top3）；
- 响应协议不含 audit 字段（节点状态统一进 Langfuse）；
- 新增 previous_results/follow_up：支持主 Agent 会话内多轮追问（方式 B）。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# 固定返回数量：相似度最高的 3 个。
TOP_N = 3

# 相似个例匹配子 Agent 的能力说明，供 Deep Agents 调度提示使用。
SMART_CASE_MATCH_DESCRIPTION = (
    "仅当用户描述的是【不在知识库中的当前/新发生灾害过程】"
    "（实况/环流/强度描述，知识库预检未命中、问题无具体库内日期锚点）"
    "并要求分析、预警、预报或参考时，才从历史个例库中选出相似度最高的 "
    "3 个历史个例，输出匹配理由、逐例参考经验、关键差异、历史证据与"
    "跨个例综合预报/预警提示。"
    "若该过程已在知识库预检命中（如用户给出库内已有具体日期/个例名称），"
    "不要调用本 Agent，直接做库内分析。"
    "触发场景：当前/新过程实况描述 + 帮我分析 / 作出预警 / 怎么做预报 / "
    "有没有类似过程 / 像哪次 / 历史参考。"
)


class SmartCaseMatchRequest(BaseModel):
    """页面/主 Agent 提交的新灾害过程描述（同步匹配入口）。"""

    process_name: str = Field(default="", max_length=120, description="新过程名称")
    start_date: str = Field(default="", max_length=40, description="过程开始日期")
    end_date: str = Field(default="", max_length=40, description="过程结束日期")
    date: str = Field(default="", max_length=80, description="自然语言日期补充")
    disaster_types: list[str] = Field(default_factory=list, description="灾害类型")
    affected_areas: list[str] = Field(default_factory=list, description="影响地市或区域")
    observation_description: str = Field(default="", max_length=6000, description="实况描述")
    circulation_description: str = Field(default="", max_length=6000, description="环流形势描述")
    intensity_description: str = Field(default="", max_length=3000, description="强度和持续时间描述")
    metric_descriptions: dict[str, str] = Field(default_factory=dict, description="按灾种识别出的指标及原文描述")
    raw_query: str = Field(default="", max_length=6000, description="自然语言补充描述")
    progress_id: str = Field(default="", max_length=80, description="页面进度跟踪编号")
    diversity_mode: Literal["off", "moderate"] = Field(default="moderate", description="结果多样性控制")
    include_images: bool = Field(default=True, description="是否返回证据图片")
    # 多轮追问（方式 B）：上一次匹配结果 + 本次追问文本；两者都为空时是首次匹配。
    previous_results: dict[str, Any] | None = Field(
        default=None, description="上一次委派的 SmartCaseMatchResponse（追问上下文）"
    )
    follow_up: str = Field(default="", max_length=2000, description="本次追问文本")

    @model_validator(mode="after")
    def validate_content(self) -> "SmartCaseMatchRequest":
        """保证请求至少包含灾种、地区或日期中的可用业务条件。"""
        # 多轮追问：携带 previous_results + follow_up 时本身就是合法请求。
        if self.previous_results and self.follow_up.strip():
            return self
        if not (
            self.disaster_types
            or self.affected_areas
            or self.start_date
            or self.end_date
            or self.date
            or self.raw_query.strip()
        ):
            raise ValueError("请至少填写灾害类型、影响区域或过程日期")
        return self


class SmartCaseMatchResponse(BaseModel):
    """对外返回的稳定结果协议（不含 audit，可观测性走 Langfuse）。"""

    run_id: str = Field(description="本次匹配任务的唯一标识，用于日志追踪")
    status: Literal["completed", "degraded", "failed"] = Field(
        description="任务状态：completed=正常完成，degraded=降级完成，failed=失败"
    )
    query_summary: dict[str, Any] = Field(
        description="用户输入的结构化摘要（灾种、区域、日期等）"
    )
    matched_cases: list[dict[str, Any]] = Field(
        description="匹配到的历史相似个例列表（固定最多 3 个，按相似度降序）"
    )
    forecast_summary: dict[str, Any] = Field(
        default_factory=dict, description="基于相似个例推导的预报结论摘要"
    )
    forecast_tips: list[dict[str, Any]] = Field(
        default_factory=list, description="预报提示与业务关注点列表"
    )
    warnings: list[str] = Field(
        default_factory=list, description="警告信息列表（不足/降级等）"
    )


class SmartCaseMatchStructuredReply(BaseModel):
    """相似个例子 Agent 的结构化回复（deepagents response_format 用）。

    让子 Agent 只生成一段 ≤500 字的中文研判摘要（不逐条重写 Top3 明细），并把工具返回的 structured 字段
    （matched_cases / forecast_summary / forecast_tips / warnings）原样带回
    给主 Agent，保证前端 top3 卡片与研判面板有结构化数据可渲染。

    参数说明：
        report: 面向用户的中文研判摘要（Markdown），≤500 字，概述匹配结论与预警要点；Top3 明细由 matched_cases 结构化字段承载，禁止逐条重写。
        matched_cases: smart_case_match_search 返回的 matched_cases 原样拷贝（最多 3 个）。
        forecast_summary: smart_case_match_search 返回的 forecast_summary 原样拷贝。
        forecast_tips: smart_case_match_search 返回的 forecast_tips 原样拷贝。
        warnings: 匹配过程中的警告信息。
    """

    report: str = Field(default="", max_length=800, description="面向用户的中文研判摘要（一句话，≤100 字）")
    matched_cases: list[dict[str, Any]] = Field(
        default_factory=list, description="匹配到的历史相似个例列表（最多 3 个，按相似度降序）"
    )
    forecast_summary: dict[str, Any] = Field(
        default_factory=dict, description="基于相似个例推导的预报结论摘要"
    )
    forecast_tips: list[dict[str, Any]] = Field(
        default_factory=list, description="预报提示与业务关注点列表"
    )
    warnings: list[str] = Field(default_factory=list, description="警告信息列表")


