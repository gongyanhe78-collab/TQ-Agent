"""相似个例智能匹配体的数据协议（rebuild 版）。

与旧分支差异：
- 移除可配置 top_n：固定返回相似度最高的 3 个（top3）；
- 响应协议不含 audit 字段（节点状态统一进 Langfuse）；
- 新增 previous_results/follow_up：支持主 Agent 会话内多轮追问（方式 B）。
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field, model_validator

# 固定返回数量：相似度最高的 3 个。
TOP_N = 3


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


class NaturalLanguageMatchRequest(BaseModel):
    """聊天页面提交的单轮自然语言过程描述（阶段二 SSE 用）。"""

    message: str = Field(min_length=2, max_length=6000, description="自然语言天气过程描述")
    progress_id: str = Field(default="", max_length=80, description="页面进度跟踪编号")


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


class SmartCaseState(TypedDict, total=False):
    """LangGraph 节点之间传递的内部状态。

    total=False 表示所有字段均为可选；各节点只读写自己关心的字段。
    运行时是普通 dict，不做校验；节点状态通过 Langfuse observation 落盘。
    """

    run_id: str
    client_progress_id: str
    request: dict[str, Any]
    query: dict[str, Any]
    all_cases: list[dict[str, Any]]
    candidate_cases: list[dict[str, Any]]
    scored_cases: list[dict[str, Any]]
    selected_cases: list[dict[str, Any]]
    candidate_rank_audit: dict[str, Any]
    enriched_cases: list[dict[str, Any]]
    case_references: list[dict[str, Any]]
    forecast_summary: dict[str, Any]
    forecast_tips: list[dict[str, Any]]
    final_output: dict[str, Any]
    warnings: list[str]
    # Langfuse 埋点用的节点状态快照（不随响应返回）。
    node_status: dict[str, Any]
    deadline_monotonic: float | None
