# -*- coding: utf-8 -*-
"""长期记忆接口：列表/确认激活/修改/删除（全部绑定当前用户）。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.api.dependencies import CurrentUserDep, MemoryServiceDep, ServicesDep

router = APIRouter(prefix="/api/memories", tags=["memories"])


class ExtractSessionRequest(BaseModel):
    """画像提取请求：指定会话编号（只允许操作当前用户的会话）。"""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=64)


class MemoryUpdateRequest(BaseModel):
    """记忆编辑请求：可只传要修改的字段。

    参数说明：
        status: 传 "active" 表示把候选确认激活。
        content: 记忆正文（修改内容）。
        memory_type: 记忆类型（preference/region/habit）。
        confidence: 置信度（0~1）。
    """

    model_config = ConfigDict(extra="forbid")

    status: str | None = None
    content: str | None = Field(default=None, max_length=500)
    memory_type: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


@router.get("")
def list_memories(
    memory_service: MemoryServiceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """返回当前用户可见的长期记忆（active + candidate），不暴露内部向量。"""
    return memory_service.list_for_user(str(user["user_id"]))


@router.post("/extract-session")
async def extract_session(
    payload: ExtractSessionRequest,
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """调度当前会话的长期画像 LLM 结构化提取（异步，不阻塞响应）。

    打开记忆管理 / 空闲定时时调用；实际提取由后台任务完成，
    返回调度状态（scheduled/running/disabled）。

    参数说明：
        payload: {session_id}，仅允许操作当前用户自己的会话。
        services: 服务容器，读取画像提取任务服务。
        user: 当前登录用户。
    """
    tasks_for = getattr(services, "profile_extract_tasks_for", None)
    if tasks_for is None:
        raise HTTPException(status_code=503, detail="画像提取服务未就绪")
    store = services.session_store_for(str(user["user_id"]))
    session = store.get_session(str(payload.session_id))
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")
    result = tasks_for().schedule(str(user["user_id"]), str(payload.session_id))
    return {
        "ok": bool(result.get("ok")),
        "status": str(result.get("status") or "scheduled"),
    }


@router.patch("/{memory_id}")
def patch_memory(
    memory_id: str,
    payload: MemoryUpdateRequest,
    memory_service: MemoryServiceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """确认候选为 active，或修改记忆正文/类型/置信度。"""
    user_id = str(user["user_id"])
    if payload.status == "active":
        result = memory_service.activate(user_id, memory_id)
    elif any(
        value is not None
        for value in (payload.content, payload.memory_type, payload.confidence)
    ):
        result = memory_service.update(
            user_id,
            memory_id,
            content=payload.content,
            memory_type=payload.memory_type,
            confidence=payload.confidence,
        )
    else:
        result = memory_service.activate(user_id, memory_id)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="记忆不存在或无权访问")
    return result


@router.delete("/{memory_id}")
def delete_memory(
    memory_id: str,
    memory_service: MemoryServiceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """软删除当前用户的一条长期记忆。"""
    result = memory_service.delete(str(user["user_id"]), str(memory_id))
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="记忆不存在或无权访问")
    return result
