"""Deep Agents harness 适配入口（兼容导出）。

实现按职责拆分为 runtime_tools / subagent_specs / factory / ab_router 四个模块，
本文件保留原有公开符号，确保外部导入路径与调用方式不变。
"""

from __future__ import annotations

from app.agents.harness.ab_router import AbDeepAgentRouter
from app.agents.harness.factory import (
    _PRODUCTION_SYSTEM_PROMPT,
    _WRITE_TODOS_SYSTEM_PROMPT,
    _WRITE_TODOS_TOOL_DESCRIPTION,
    build_deep_agent,
    build_production_agent,
)
from app.agents.harness.runtime_tools import (
    ALLOWED_TOOL_NAMES,
    _SCM_AGENT_CASE_KEEP_FIELDS,
    _shared_scm_redis,
    _trim_scm_result_for_agent,
    build_runtime_tools,
)
from app.agents.harness.subagent_specs import build_subagent_specs

__all__ = [
    "ALLOWED_TOOL_NAMES",
    "_PRODUCTION_SYSTEM_PROMPT",
    "_SCM_AGENT_CASE_KEEP_FIELDS",
    "_WRITE_TODOS_SYSTEM_PROMPT",
    "_WRITE_TODOS_TOOL_DESCRIPTION",
    "_shared_scm_redis",
    "_trim_scm_result_for_agent",
    "AbDeepAgentRouter",
    "build_deep_agent",
    "build_production_agent",
    "build_runtime_tools",
    "build_subagent_specs",
]
