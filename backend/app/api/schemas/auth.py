"""认证接口请求模型。"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RegisterRequest(BaseModel):
    """注册请求：用户名 + 密码。"""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64, examples=["zhangsan"])
    password: str = Field(min_length=8, max_length=128, examples=["abc12345"])


class LoginRequest(BaseModel):
    """登录请求：用户名 + 密码。"""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=1, max_length=128)
