"""MCP 桥接冒烟：验证 MCP server 连接与工具调用（阶段12）。

用法（需在容器内安装 mcp<2 并开启 MCP_ENABLED=1）：
    python scripts/mcp_smoke.py
遍历 config/mcp_servers.json 中启用的 server：列出工具、用空参数调用首个工具，
打印结果；任一环节失败打印错误并以非 0 退出。
"""

from __future__ import annotations


from app.core.config import Settings
from app.agents.tools.mcp_bridge import (
    call_mcp_tool,
    list_mcp_tools,
    load_mcp_servers,
)


def main() -> int:
    """执行冒烟验证；全部通过返回 0。"""
    settings = Settings.from_env()
    if not settings.mcp_enabled:
        print("MCP_ENABLED=0，未启用 MCP，跳过冒烟验证。")
        return 0
    servers = load_mcp_servers(settings)
    if not servers:
        print("未发现启用的 MCP server（请检查 MCP_SERVERS_PATH 配置）。")
        return 1
    ok = True
    for server in servers:
        name = str(server.get("name") or "unknown")
        tools = list_mcp_tools(server, settings)
        if not tools:
            print(f"[FAIL] server={name} 工具发现失败（连接或 list_tools 异常）")
            ok = False
            continue
        print(f"[OK] server={name} 发现工具: {[t['name'] for t in tools]}")
        first = tools[0]
        result = call_mcp_tool(server, first["name"], {}, settings)
        if result.get("error"):
            print(f"[FAIL] server={name} 调用 {first['name']} 失败: {result['error']}")
            ok = False
        else:
            print(f"[OK] server={name} 调用 {first['name']} => {result['content'][:200]}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
