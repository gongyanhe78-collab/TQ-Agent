"""会话管理接口：列表/新建/详情/改名/删除/flush/历史消息/运行记录。

所有资源都通过 SessionStoreDep 绑定当前用户，禁止请求体指定用户身份。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status

from app.api.dependencies import (
    CurrentUserDep,
    SessionPersistenceDep,
    SessionStoreDep,
)
from app.api.schemas.sessions import SessionTitleRequest

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


def _require_session(store: Any, session_id: str) -> dict:
    """读取当前用户会话，不存在时抛出 404。"""
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问")
    return session


@router.get("")
def list_sessions(store: SessionStoreDep) -> dict[str, Any]:
    """当前用户会话列表（按最近活动时间倒序）。"""
    return {"sessions": store.list_sessions()}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_session(payload: SessionTitleRequest, store: SessionStoreDep) -> dict:
    """新建一个空会话。"""
    return store.create_session(title=payload.title or None)


@router.get("/{session_id}")
def get_session(session_id: str, store: SessionStoreDep) -> dict:
    """会话详情。"""
    return _require_session(store, session_id)


@router.patch("/{session_id}")
def rename_session(
    session_id: str,
    payload: SessionTitleRequest,
    store: SessionStoreDep,
) -> dict:
    """重命名会话标题。"""
    _require_session(store, session_id)
    try:
        return store.update_session_title(session_id, payload.title)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="会话不存在或无权访问") from exc


@router.delete("/{session_id}")
def delete_session(
    session_id: str,
    store: SessionStoreDep,
    persistence: SessionPersistenceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """删除会话及其消息/运行/状态（CASCADE），并清理 Redis 写缓冲。"""
    _require_session(store, session_id)
    # 先强制 flush，避免删除后残留未落库数据；失败不阻塞删除。
    try:
        persistence.flush("", session_id)
        persistence.clear_pending("", session_id)
    except Exception:  # noqa: BLE001 - 清理失败不阻塞删除
        pass
    store.delete_session(session_id)
    return {"ok": True}


@router.post("/{session_id}/flush")
def flush_session(
    session_id: str,
    store: SessionStoreDep,
    persistence: SessionPersistenceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """强制把写缓冲落库（切换/离开会话时调用，幂等）。"""
    _require_session(store, session_id)
    count = persistence.flush(str(user["user_id"]), session_id)
    return {"ok": True, "flushed": count}


@router.get("/{session_id}/messages")
def list_messages(
    session_id: str,
    store: SessionStoreDep,
    persistence: SessionPersistenceDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """会话历史消息：PG 权威 + 未 flush 的缓冲消息合并返回。"""
    _require_session(store, session_id)
    messages = store.list_messages(session_id)
    pending = persistence.list_pending_messages(str(user["user_id"]), session_id)
    merged = messages + pending
    merged.sort(key=lambda item: (item.get("created_at") or "", item.get("message_id") or 0))
    return {"messages": merged}


@router.get("/{session_id}/messages/{message_id}")
def get_message(
    session_id: str,
    message_id: int,
    store: SessionStoreDep,
) -> dict:
    """按需回查单轮完整消息（含证据元数据）。"""
    _require_session(store, session_id)
    message = store.get_message(session_id, message_id)
    if message is None:
        raise HTTPException(status_code=404, detail="消息不存在或无权访问")
    return message


@router.get("/{session_id}/agent-runs")
def list_agent_runs(session_id: str, store: SessionStoreDep) -> dict[str, Any]:
    """会话内运行记录列表。"""
    _require_session(store, session_id)
    return {"agent_runs": store.list_agent_runs(session_id)}


@router.get("/{session_id}/agent-runs/{run_id}")
def get_agent_run(session_id: str, run_id: str, store: SessionStoreDep) -> dict:
    """按需回查单次运行完整细节（工具调用 / 中间输出）。"""
    _require_session(store, session_id)
    run = store.get_agent_run(session_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="运行记录不存在或无权访问")
    return run