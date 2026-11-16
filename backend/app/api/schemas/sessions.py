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