"""请求级动态配置上下文（阶段8：灰度发布）。

把「当前请求解析出的模型灰度结果」放进 ContextVar，供模型客户端与可观测性
埋点读取，避免把配置服务引用层层透传到 LLM 调用点（core 不依赖 services，
这里放在 core 层，langfuse/metrics/chat 直接读取，无循环导入）。

结构（双槽位，兼容旧单槽写法）：
    旧写法（兼容）：set_model_resolution({"model": ..., "variant": ..., ...})
        等价于只设置 chat 槽位；
    新写法：set_model_resolution({
        "chat":      {"model": ..., "variant": ..., "config_version": ..., "key": "dashscope_chat_model"},
        "supervisor": {"model": ..., "variant": ..., "config_version": ..., "key": "dashscope_supervisor_model"},
    })

用法：
    set_model_resolution({...})
    current_model_resolution()          # 返回 chat 槽位（兼容旧读取语义）
    current_model_resolution_for(role)  # 返回指定槽位（chat / supervisor）
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

# 当前请求的模型灰度解析结果；未设置时为 None。
# 结构：双槽位 dict {"chat": {...}, "supervisor": {...}}；
# 旧单槽 dict（只含 model/variant 等键）会被 set_model_resolution 包装为 chat 槽位，保持兼容。
_model_resolution_var: ContextVar[dict[str, Any] | None] = ContextVar(
    "risk_model_resolution", default=None
)

# 支持的槽位（模型角色）。
_SLOTS = ("chat", "supervisor")


def set_model_resolution(resolution: dict[str, Any] | None) -> None:
    """设置当前请求的模型灰度解析结果。

    参数说明：
        resolution: 双槽位结构 {"chat": {...}, "supervisor": {...}}；或旧版单槽结构
            {"model": ..., "variant": ..., "config_version": ..., "key": ...}
            （等价于只设置 chat 槽位）；传 None 清空。
    """
    if resolution is None:
        _model_resolution_var.set(None)
        return
    if any(slot in resolution for slot in _SLOTS):
        # 双槽位结构：直接存储。
        _model_resolution_var.set(dict(resolution))
    else:
        # 旧版单槽结构：包装为 chat 槽位，保持向后兼容。
        _model_resolution_var.set({"chat": dict(resolution)})


def current_model_resolution() -> dict[str, Any] | None:
    """读取当前请求的 chat 槽位灰度解析结果（兼容旧读取语义）；未设置返回 None。

    返回：
        {"model": ..., "variant": ..., "config_version": ..., "key": ...} 或 None。
    """
    value = _model_resolution_var.get()
    if not value:
        return None
    if "chat" in value or "supervisor" in value:
        # 双槽位结构：返回 chat 槽位（只设 supervisor 时 chat 槽位为 None）。
        return value.get("chat")
    return value


def current_model_resolution_for(role: str) -> dict[str, Any] | None:
    """读取当前请求指定槽位（模型角色）的灰度解析结果。

    参数说明：
        role: 模型角色，chat（子 Agent/普通对话）或 supervisor（主 Agent）。
    返回：
        对应槽位的 {"model", "variant", "config_version", "key"} 或 None；
        仅设置单槽（旧写法）时，chat 槽位可读、supervisor 槽位为 None。
    """
    value = _model_resolution_var.get()
    if not value:
        return None
    if "chat" in value or "supervisor" in value:
        return value.get(role)
    # 旧版单槽结构：仅 chat 槽位可读。
    return value if role == "chat" else None


__all__ = [
    "set_model_resolution",
    "current_model_resolution",
    "current_model_resolution_for",
]
