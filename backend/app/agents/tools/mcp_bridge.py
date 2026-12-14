"""MCP 工具桥接：按 MCP 协议连接外部工具生态（阶段12）。

设计要点：
- 用官方 mcp SDK 作为 client（stdio / SSE 两种传输），把外部 MCP server 的
  list_tools 结果映射为现有 langchain StructuredTool，供 Supervisor 发现与调用；
- 调用结果统一转成 {content, evidence, source, ...} 格式，复用证据回流链路；
- 异常隔离：MCP server 不可用/调用失败只影响该工具本身，绝不影响自建工具
  （配合阶段5的 record_fallback 指标上报）；
- MCP_ENABLED=0 时完全不起作用，也不 import mcp 包（容器未装也不影响主流程）。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from app.core.config import Settings
from app.observability.metrics import record_fallback


def load_mcp_servers(settings: Settings) -> list[dict[str, Any]]:
    """读取 MCP server 配置；未启用或配置缺失返回空列表。

    参数说明：
        settings: 项目配置（mcp_enabled / mcp_servers_path）。
    返回：
        启用的 MCP server 描述列表（name/transport/command|url/enabled）。
    """
    if not getattr(settings, "mcp_enabled", False):
        return []
    path = Path(getattr(settings, "mcp_servers_path", "") or "")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    servers = payload.get("servers", []) if isinstance(payload, dict) else []
    return [
        server for server in servers
        if isinstance(server, dict) and server.get("enabled", True)
    ]


def _json_schema_to_pydantic(
    name: str,
    schema: dict[str, Any] | None,
) -> type[BaseModel]:
    """把 MCP 工具的 JSON Schema inputSchema 转成 pydantic 参数模型。

    参数说明：
        name: 模型名（工具名）。
        schema: MCP inputSchema（JSON Schema 子集）。
    返回：
        pydantic BaseModel 子类；字段缺失时退化为空模型。
    """
    schema = schema or {}
    properties = schema.get("properties", {}) or {}
    required = set(schema.get("required", []) or [])
    fields: dict[str, Any] = {}
    for prop_name, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        py_type = _map_json_type(prop.get("type"))
        description = str(prop.get("description") or prop_name)
        if prop_name in required:
            fields[prop_name] = (py_type, Field(description=description))
        else:
            fields[prop_name] = (py_type | None, Field(default=None, description=description))
    if not fields:
        return type(name, (BaseModel,), {"__annotations__": {}})
    return create_model(name, **fields)


def _map_json_type(json_type: str | None) -> type:
    """把 JSON Schema 类型映射为 python 类型。"""
    mapping: dict[str, type] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    return mapping.get(str(json_type or ""), Any)


def _result_to_tool_result(result: Any) -> dict[str, Any]:
    """把 MCP CallToolResult 转成现有工具返回格式。

    参数说明：
        result: mcp SDK 的 CallToolResult（content 文本块列表 + structuredContent）。
    返回：
        {"content": 文本摘要, "evidence": [], "source": "mcp", ...}。
    """
    content_parts: list[str] = []
    blocks = getattr(result, "content", None) or []
    if isinstance(blocks, list):
        for block in blocks:
            text = None
            if hasattr(block, "text"):
                text = block.text
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
            if text:
                content_parts.append(str(text))
    text = "\n".join(content_parts).strip()
    payload: dict[str, Any] = {
        "content": text,
        "evidence": [],
        "source": "mcp",
    }
    structured = getattr(result, "structuredContent", None)
    if structured:
        payload["structured_content"] = json.dumps(structured, ensure_ascii=False)
    is_error = bool(getattr(result, "isError", False))
    if is_error:
        payload["error"] = text or "MCP 工具返回错误"
    return payload


def _run_in_thread(coro_factory: Any, timeout: float = 60.0) -> Any:
    """在独立线程中运行 async 协程，避免与调用方事件循环冲突。"""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: asyncio.run(coro_factory()))
        return future.result(timeout=timeout)


async def _list_mcp_tools_async(
    server: dict[str, Any],
    settings: Settings,
) -> list[dict[str, Any]]:
    """连接 MCP server 并列出工具（async 实现）。"""
    from mcp import ClientSession
    transport = str(server.get("transport") or "stdio")
    cwd = str(getattr(settings, "project_root", Path.cwd()))
    if transport == "sse":
        from mcp.client.sse import sse_client
        url = str(server.get("url") or "")
        async with sse_client(url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return _serialize_tools(result)
    # 默认 stdio
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client
    command = list(server.get("command") or ["python"])
    params = StdioServerParameters(command=command[0], args=command[1:], cwd=cwd)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            return _serialize_tools(result)


def _serialize_tools(result: Any) -> list[dict[str, Any]]:
    """把 ListToolsResult 序列化为普通 dict 列表。"""
    items = []
    for tool in getattr(result, "tools", []) or []:
        items.append({
            "name": str(getattr(tool, "name", "")),
            "description": str(getattr(tool, "description", "") or ""),
            "inputSchema": getattr(tool, "inputSchema", None) or {},
        })
    return items


def list_mcp_tools(
    server: dict[str, Any],
    settings: Settings,
) -> list[dict[str, Any]]:
    """同步列出某 MCP server 的工具；失败返回空列表（异常隔离）。"""
    try:
        return _run_in_thread(lambda: _list_mcp_tools_async(server, settings), timeout=30.0)
    except Exception:
        record_fallback("mcp", f"list:{server.get('name', 'unknown')}")
        return []


async def _call_mcp_tool_async(
    server: dict[str, Any],
    tool_name: str,
    arguments: dict[str, Any],
    settings: Settings,
) -> Any:
    """调用 MCP 工具（async 实现）。"""
    from mcp import ClientSession
    transport = str(server.get("transport") or "stdio")
    cwd = str(getattr(settings, "project_root", Path.cwd()))
    if transport == "sse":
        from mcp.client.sse import sse_client
        url = str(server.get("url") or "")
        async with sse_client(url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await session.call_tool(tool_name, arguments or {})
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client
    command = list(server.get("command") or ["python"])
    params = StdioServerParameters(command=command[0], args=command[1:], cwd=cwd)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await session.call_tool(tool_name, arguments or {})


def call_mcp_tool(
    server: dict[str, Any],
    tool_name: str,
    arguments: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    """同步调用 MCP 工具并转成统一返回格式。

    参数说明：
        server: MCP server 描述。
        tool_name: MCP 工具名。
        arguments: 工具参数。
        settings: 项目配置。
    返回：
        {"content", "evidence", "source"} 字典；调用失败返回含 error 的字典。
    """
    try:
        result = _run_in_thread(
            lambda: _call_mcp_tool_async(server, tool_name, arguments, settings),
            timeout=60.0,
        )
        return _result_to_tool_result(result)
    except Exception as exc:  # noqa: BLE001 - MCP 异常必须隔离，不影响自建工具
        record_fallback("mcp", f"{tool_name}:{type(exc).__name__}")
        return {
            "content": f"MCP 工具 {tool_name} 调用失败：{exc}",
            "evidence": [],
            "source": "mcp",
            "error": str(exc),
        }


def _make_mcp_tool(
    server: dict[str, Any],
    mcp_tool: dict[str, Any],
    settings: Settings,
) -> StructuredTool:
    """把单个 MCP 工具映射为 langchain StructuredTool。

    参数说明：
        server: MCP server 描述（供调用时定位）。
        mcp_tool: MCP 工具 dict（name/description/inputSchema）。
        settings: 项目配置。
    返回：
        langchain StructuredTool；工具名带 mcp_<server>_ 前缀避免与自建工具冲突。
    """
    server_name = str(server.get("name") or "mcp")
    tool_name = str(mcp_tool.get("name") or "tool")
    full_name = f"mcp_{server_name}_{tool_name}"
    args_schema = _json_schema_to_pydantic(f"{full_name}Args", mcp_tool.get("inputSchema"))

    def func(**kwargs: Any) -> dict[str, Any]:
        """调用外部 MCP 工具，结果转统一格式（证据回流）。"""
        return call_mcp_tool(server, tool_name, kwargs, settings)

    return StructuredTool.from_function(
        func=func,
        name=full_name,
        description=str(mcp_tool.get("description") or f"外部 MCP 工具 {tool_name}"),
        args_schema=args_schema,
    )


def build_mcp_tools(settings: Settings) -> list[StructuredTool]:
    """构建全部启用的 MCP 工具；任一 server 失败都不影响其它工具。

    参数说明：
        settings: 项目配置。
    返回：
        langchain StructuredTool 列表；MCP 未启用或不可用时为空列表。
    """
    tools: list[StructuredTool] = []
    for server in load_mcp_servers(settings):
        listed = list_mcp_tools(server, settings)
        for mcp_tool in listed:
            try:
                tools.append(_make_mcp_tool(server, mcp_tool, settings))
            except Exception:  # noqa: BLE001 - 单个工具映射失败跳过
                continue
    return tools


__all__ = [
    "build_mcp_tools",
    "call_mcp_tool",
    "list_mcp_tools",
    "load_mcp_servers",
    "_json_schema_to_pydantic",
    "_result_to_tool_result",
]
