"""MCP 桥接单元测试：配置解析、Schema 映射、结果转换、注册表隔离（阶段12）。

说明：真实 stdio 集成用例依赖 mcp 包，未安装时自动跳过；
其余用例只测纯函数与注册表隔离，不依赖外部 server。
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from langchain_core.tools import tool

from app.agents.tools.mcp_bridge import (
    _json_schema_to_pydantic,
    _result_to_tool_result,
    build_mcp_tools,
    load_mcp_servers,
)
from app.agents.tools.registry import ToolRegistry, build_tool_registry
from app.core.config import Settings


def _make_settings(tmp_path, enabled=True, servers=None) -> Settings:
    """构造 MCP 相关的 Settings：写临时 server 配置 + 环境变量。"""
    cfg = tmp_path / "mcp_servers.json"
    cfg.write_text(json.dumps({"servers": servers or []}), encoding="utf-8")
    os.environ["MCP_ENABLED"] = "1" if enabled else "0"
    os.environ["MCP_SERVERS_PATH"] = str(cfg)
    return Settings.from_env()


@tool
def _fake_builtin_tool(_: str = "x") -> str:
    """自建假工具，用于注册表隔离测试。"""
    return "ok"


class LoadServersTest(unittest.TestCase):
    """配置解析测试。"""

    def test_disabled_returns_empty(self) -> None:
        settings = _make_settings(tmp_path=self._tmp(), enabled=False)
        self.assertEqual(load_mcp_servers(settings), [])

    def test_enabled_filters_disabled(self) -> None:
        servers = [
            {"name": "a", "enabled": True},
            {"name": "b", "enabled": False},
            {"name": "c"},
        ]
        settings = _make_settings(tmp_path=self._tmp(), enabled=True, servers=servers)
        names = [item["name"] for item in load_mcp_servers(settings)]
        self.assertEqual(names, ["a", "c"])

    def test_missing_file_returns_empty(self) -> None:
        os.environ["MCP_ENABLED"] = "1"
        os.environ["MCP_SERVERS_PATH"] = str(self._tmp() / "not-exist.json")
        self.assertEqual(load_mcp_servers(Settings.from_env()), [])

    @staticmethod
    def _tmp() -> Path:
        """返回测试专用临时目录（复用 unittest 无 tmp_path 的兼容方案）。"""
        import tempfile
        path = Path(tempfile.mkdtemp(prefix="mcp_test_"))
        os.environ["MCP_SERVERS_PATH"] = str(path / "mcp_servers.json")
        return path


class SchemaMappingTest(unittest.TestCase):
    """MCP JSON Schema -> pydantic 模型映射测试。"""

    def test_maps_typed_fields_and_required(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "城市"},
                "days": {"type": "integer", "description": "天数"},
            },
            "required": ["city"],
        }
        model = _json_schema_to_pydantic("WeatherArgs", schema)
        instance = model(city="太原")
        self.assertEqual(instance.city, "太原")
        self.assertIsNone(instance.days)
        # required 字段缺失应校验失败
        with self.assertRaises(Exception):
            model()

    def test_empty_schema_falls_back(self) -> None:
        model = _json_schema_to_pydantic("EmptyArgs", {})
        # 空模型应可无参构造
        model()


class ResultConversionTest(unittest.TestCase):
    """CallToolResult -> 统一返回格式转换测试。"""

    def test_text_blocks_join(self) -> None:
        class _Block:
            def __init__(self, text: str) -> None:
                self.text = text

        class _Result:
            content = [_Block("hello"), _Block("world")]

        result = _result_to_tool_result(_Result())
        self.assertEqual(result["content"], "hello\nworld")
        self.assertEqual(result["source"], "mcp")
        self.assertEqual(result["evidence"], [])

    def test_error_flag_marks_error(self) -> None:
        class _Result:
            content = []
            isError = True

        result = _result_to_tool_result(_Result())
        self.assertIn("error", result)


class BuildToolsTest(unittest.TestCase):
    """build_mcp_tools 开关测试。"""

    def test_disabled_returns_empty(self) -> None:
        settings = _make_settings(tmp_path=LoadServersTest._tmp(), enabled=False)
        self.assertEqual(build_mcp_tools(settings), [])


class RegistryTest(unittest.TestCase):
    """统一注册表与异常隔离测试。"""

    def test_registry_combines_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(_fake_builtin_tool)
        registry.register(_fake_builtin_tool)
        self.assertEqual(len(registry.all_tools()), 2)
        self.assertEqual(registry.names(), ["_fake_builtin_tool", "_fake_builtin_tool"])

    def test_build_registry_isolates_mcp_failure(self) -> None:
        # 指向必然失败的 MCP server：注册表仍应保留自建工具。
        bad_server = {"name": "bad", "transport": "stdio", "command": ["python", "-c", "raise"]}
        settings = _make_settings(tmp_path=LoadServersTest._tmp(), enabled=True, servers=[bad_server])
        registry = build_tool_registry(settings, [_fake_builtin_tool])
        self.assertEqual(len(registry.all_tools()), 1)
        self.assertEqual(registry.names(), ["_fake_builtin_tool"])


def _import_mcp_ok() -> bool:
    """检测 mcp 包是否可用。"""
    try:
        import mcp  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_import_mcp_ok(), "mcp 包未安装，跳过真实 stdio 集成用例")
class McpIntegrationTest(unittest.TestCase):

    """真实 stdio MCP server 集成（示例 time_server）。"""

    def test_discover_and_call(self) -> None:
        server = {
            "name": "time_weather",
            "transport": "stdio",
            "command": ["python", "scripts/mcp_servers/time_server.py"],
            "enabled": True,
        }
        settings = _make_settings(tmp_path=LoadServersTest._tmp(), enabled=True, servers=[server])
        tools = build_mcp_tools(settings)
        names = [getattr(t, "name", "") for t in tools]
        self.assertIn("mcp_time_weather_get_current_time", names)
        self.assertIn("mcp_time_weather_get_weather", names)
        # 找到 get_weather 工具并调用
        target = next(t for t in tools if getattr(t, "name", "") == "mcp_time_weather_get_weather")
        result = target.invoke({"city": "太原"})
        self.assertIn("content", result)
        self.assertIn("太原", result["content"])


if __name__ == "__main__":
    unittest.main()
