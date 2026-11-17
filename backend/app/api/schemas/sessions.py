"""会话接口请求模型。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SessionTitleRequest(BaseModel):
    """新建/重命名会话的标题请求。

    参数说明：
        title: 会话标题；为空时后端回退为"新会话"。
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(default="", max_length=200)


class MessageFeedbackRequest(BaseModel):
    """保存消息互斥反馈的请求。

    参数说明：
        client_id: 浏览器端稳定客户端编号，用于幂等与恢复选中态。
        rating: love / needs_improvement / none 三态。
        reason: 需要改进时的原因说明（可选）。
    """

    model_config = ConfigDict(extra="forbid")

    client_id: str = Field(min_length=1, max_length=64)
    rating: str = Field(min_length=1, max_length=24)
    reason: str = Field(default="", max_length=1000)


class MessageIssueRequest(BaseModel):
    """上报消息问题的请求。

    参数说明：
        client_id: 浏览器端稳定客户端编号。
        category: 问题分类（如 off_topic / fact_error / missing_information）。
        description: 用户问题说明（可选）。
    """

    model_config = ConfigDict(extra="forbid")

    client_id: str = Field(min_length=1, max_length=64)
    category: str = Field(min_length=1, max_length=32)
    description: str = Field(default="", max_length=2000)
