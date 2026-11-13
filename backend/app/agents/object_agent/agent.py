"""Object 子 Agent：纯规则工具执行器（无 ReAct）。"""

from __future__ import annotations

import time
from typing import Any, Callable

from app.core.config import Settings
from app.agents.protocol import ResultMessage, SubAgentStatus, TaskMessage
from app.agents.tools.schemas import ObjectLookupParams


class ObjectAgent:
    """对象存储图件装配子 Agent（工具执行器，无 LLM / 无反思）。

    参数说明：
        settings: 项目配置。
        image_lookup: object_lookup_images 确定性工具；可注入便于测试。
    """

    def __init__(
        self,
        settings: Settings,
        image_lookup: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.image_lookup = image_lookup or _default_lookup

    def run(self, task: TaskMessage) -> ResultMessage:
        """执行一次图件装配任务。

        参数说明：
            task: A2A 任务消息，context 需含 case_ids 与可选 disasters/max_images。
        返回：
            ResultMessage；图件读取成功即 completed。
        """
        started = time.monotonic()
        context = task.context
        case_ids = list(context.get("case_ids") or [])
        if not case_ids:
            return ResultMessage(
                task_id=task.task_id,
                agent_id="object_agent",
                status=SubAgentStatus.FAILED,
                reflection="缺少 case_ids，无法装配图件",
                warnings=["object_agent：case_ids 为空"],
                stats={"model_calls": 0, "tool_calls": 0,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )
        try:
            params = ObjectLookupParams(
                case_ids=case_ids,
                disasters=list(context.get("disasters") or ()),
                max_images=int(context.get("max_images") or 8),
            )
            result = self.image_lookup(self.settings, params)
            return ResultMessage(
                task_id=task.task_id,
                agent_id="object_agent",
                status=SubAgentStatus.COMPLETED,
                evidence={"images": result.get("images") or []},
                reflection=f"已装配 {len(result.get('images') or [])} 张图件",
                warnings=[],
                stats={"model_calls": 0, "tool_calls": 1,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )
        except Exception as exc:
            return ResultMessage(
                task_id=task.task_id,
                agent_id="object_agent",
                status=SubAgentStatus.FAILED,
                reflection=f"图件装配失败：{type(exc).__name__}: {exc}",
                warnings=[f"object_agent 异常：{exc}"],
                stats={"model_calls": 0, "tool_calls": 1,
                       "elapsed_ms": int((time.monotonic() - started) * 1000)},
            )


def _default_lookup(settings: Settings, params: ObjectLookupParams) -> dict[str, Any]:
    """默认 object_lookup_images 实现，延迟导入避免循环依赖。"""
    from app.agents.tools.object_tools import object_lookup_images
    return object_lookup_images(settings, params)
