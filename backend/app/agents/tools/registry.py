"""统一工具注册表：自建工具 + MCP 工具（阶段12）。

把确定性自建工具与外部 MCP 工具统一登记，供 Supervisor 一并发现与选择；
MCP 构建失败被 try/except 隔离，绝不阻断自建工具。
"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings


class ToolRegistry:
    """工具注册表。

    参数说明：
        无必填参数；用 register / register_all 逐个登记工具。
    """

    def __init__(self) -> None:
        self._tools: list[Any] = []

    def register(self, tool: Any) -> None:
        """登记单个工具。"""
        if tool is not None:
            self._tools.append(tool)

    def register_all(self, tools: list[Any]) -> None:
        """批量登记工具。"""
        for tool in tools or []:
            self.register(tool)

    def all_tools(self) -> list[Any]:
        """返回全部已登记工具（供 Supervisor 选择）。"""
        return list(self._tools)

    def names(self) -> list[str]:
        """返回全部工具名。"""
        return [getattr(tool, "name", "?") for tool in self._tools]


def build_tool_registry(
    settings: Settings,
    builtin_tools: list[Any],
) -> ToolRegistry:
    """构造注册表：先登记自建工具，再追加 MCP 工具。

    参数说明：
        settings: 项目配置（mcp_enabled 等）。
        builtin_tools: 自建 langchain 工具列表。
    返回：
        已登记自建 + MCP 工具的 ToolRegistry。
    """
    registry = ToolRegistry()
    registry.register_all(builtin_tools)
    try:
        from app.agents.tools.mcp_bridge import build_mcp_tools
        registry.register_all(build_mcp_tools(settings))
    except Exception:  # noqa: BLE001 - MCP 异常不影响自建工具
        pass
    return registry


__all__ = ["ToolRegistry", "build_tool_registry"]
