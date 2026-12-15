"""请求级动态配置上下文（阶段8：灰度发布）。

把「当前请求解析出的模型灰度结果」放进 ContextVar，供模型客户端与可观测性
埋点读取，避免把配置服务引用层层透传到 LLM 调用点（core 不依赖 services，
这里放在 core 层，langfuse/metrics/chat 直接读取，无循环导入）。

用法：
    set_model_resolution({"model": "qwen3.8-flash", "variant": "v2", "config_version": 3})
    current_model_resolution()  # -> dict 或 None
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

# 当前请求的对话模型灰度解析结果；未设置时为 None。
# 结构：{"model": str, "variant": str|None, "config_version": int, "key": str}。
_model_resolution_var: ContextVar[dict[str, Any] | None] = ContextVar(
    "risk_model_resolution", default=None
)


def set_model_resolution(resolution: dict[str, Any] | None) -> None:
    """设置当前请求的模型灰度解析结果。

    参数说明：
        resolution: {"model": 生效模型名, "variant": 变体标签或 None,
                     "config_version": 配置版本号, "key": 配置键}；传 None 清空。
    """
    _model_resolution_var.set(resolution)


def current_model_resolution() -> dict[str, Any] | None:
    """读取当前请求的模型灰度解析结果；未设置返回 None。

    返回：
        {"model": ..., "variant": ..., "config_version": ..., "key": ...} 或 None。
    """
    return _model_resolution_var.get()


__all__ = ["set_model_resolution", "current_model_resolution"]