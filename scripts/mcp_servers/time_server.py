"""示例 MCP stdio server：时间与天气查询（阶段12 MCP 生态接入演示）。

用法：
    python scripts/mcp_servers/time_server.py
依赖 mcp 包（需 mcp<2 版本：pip install "mcp<2"，v2 已将 FastMCP 改名为 MCPServer）。通过 MCP 桥接（backend/app/agents/tools/mcp_bridge.py）
以 stdio 传输方式连接，把 get_current_time / get_weather 映射为 Agent 工具。

天气返回的是内置演示数据，仅用于验证 MCP 链路，不代表真实预报。
"""

from __future__ import annotations

import json
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("time-weather-demo")

# 内置演示天气数据（城市 -> 概况），便于无外部 API 时验证链路。
_DEMO_WEATHER: dict[str, dict[str, str]] = {
    "太原": {"weather": "多云", "temperature": "18°C", "humidity": "45%", "wind": "西北风 3 级"},
    "北京": {"weather": "晴", "temperature": "22°C", "humidity": "35%", "wind": "北风 2 级"},
    "上海": {"weather": "小雨", "temperature": "20°C", "humidity": "80%", "wind": "东风 4 级"},
    "广州": {"weather": "雷阵雨", "temperature": "26°C", "humidity": "85%", "wind": "南风 3 级"},
}


@mcp.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """返回指定时区的当前日期与时间。

    参数说明：
        timezone: IANA 时区名，默认 Asia/Shanghai。
    """
    try:
        tz = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return json.dumps({"error": f"未知时区: {timezone}"}, ensure_ascii=False)
    now = __import__("datetime").datetime.now(tz)
    return json.dumps({
        "timezone": timezone,
        "iso": now.isoformat(timespec="seconds"),
        "weekday": now.strftime("%A"),
    }, ensure_ascii=False)


@mcp.tool()
def get_weather(city: str = "太原") -> str:
    """返回指定城市的天气概况（演示数据）。

    参数说明：
        city: 城市名（太原/北京/上海/广州）。
    """
    info = _DEMO_WEATHER.get(city)
    if info is None:
        return json.dumps({"error": f"暂无 {city} 的演示天气数据，可选：{list(_DEMO_WEATHER)}"}, ensure_ascii=False)
    return json.dumps({"city": city, **info}, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
