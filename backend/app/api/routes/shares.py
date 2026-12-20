"""消息共享接口：创建/撤销消息分享快照与匿名只读共享页。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from app.api.dependencies import ServicesDep, SessionStoreDep
from app.api.routes.message_actions import _assistant_message
from app.api.routes.reports import _iso_datetime
from app.services.report_export.shared_page import render_shared_message

# 会话内分享操作，由 sessions.router include 后挂载在 /api/sessions 下。
router = APIRouter(tags=["sessions"])


@router.post("/{session_id}/messages/{message_id}/share")
def share_message(
    session_id: str,
    message_id: int,
    store: SessionStoreDep,
    services: ServicesDep,
) -> dict[str, Any]:
    """创建只含当前问题和可见回答的不可变共享快照。

    参数说明：
        store: 绑定当前用户的会话仓储。
        services: 服务容器，读取分享有效期配置。
    返回：
        {token, title, created_at, expires_at, share_url}。
    """
    message = _assistant_message(store, session_id, message_id)
    source_user = store.previous_user_message(session_id, message_id)
    question = str((source_user or {}).get("content") or "")
    answer = str(message.get("content") or "")
    title = _share_title(question, answer)
    settings = getattr(services, "settings", None)
    share_ttl_days = int(getattr(settings, "share_ttl_days", 7) or 7)
    expires_at = datetime.now(UTC) + timedelta(days=max(1, share_ttl_days))
    snapshot = store.create_shared_snapshot(
        session_id,
        message_id,
        question,
        answer,
        title,
        expires_at=expires_at,
    )
    snapshot["expires_at"] = _iso_datetime(expires_at)
    snapshot["share_url"] = f"/share/{snapshot['token']}"
    return snapshot


@router.delete("/{session_id}/messages/{message_id}/share")
def revoke_message_share(
    session_id: str,
    message_id: int,
    store: SessionStoreDep,
) -> dict[str, Any]:
    """撤销当前会话内某条消息的公开分享。"""
    _assistant_message(store, session_id, message_id)
    if not store.revoke_shared_snapshot(session_id, message_id):
        raise HTTPException(status_code=404, detail="共享快照不存在或已撤销")
    return {"revoked": True, "message_id": message_id}


def _share_title(question: str, answer: str) -> str:
    """从原问题和可见回答提取稳定标题，不调用模型。"""
    years = list(dict.fromkeys(__import__("re").findall(r"(20\d{2})年", question)))
    prefix = "气象灾害问答"
    if years:
        return f"{prefix}（{years[0]}）"
    return prefix


# ---------- 公开共享页（匿名只读，无需登录令牌） ----------

share_router = APIRouter(tags=["share"])


@share_router.get("/api/shared-messages/{token}")
def get_shared_message(token: str, services: ServicesDep) -> dict:
    """返回公开共享快照（不含原会话元数据与本地路径）。

    参数说明：
        token: 共享快照令牌。
        services: 服务容器，按匿名身份构造会话仓储读取快照。
    返回：
        共享快照字典；不存在返回 404，过期/撤销返回 403。
    """
    store = services.session_store_for("anonymous")
    meta = store.shared_snapshot_meta(token)
    if meta is None:
        raise HTTPException(status_code=404, detail="共享消息不存在")
    snapshot = store.get_shared_snapshot(token)
    if snapshot is None:
        raise HTTPException(status_code=403, detail="共享消息已过期或已撤销")
    return snapshot


@share_router.get("/share/{token}")
def shared_message_page(token: str, services: ServicesDep):
    """提供最小只读共享页，所有用户文本均先做 HTML 转义。

    参数说明：
        token: 共享快照令牌。
        services: 服务容器，按匿名身份构造会话仓储读取快照。
    返回：
        HTML 页面；不存在返回 404，过期/撤销返回 403。
    """
    store = services.session_store_for("anonymous")
    meta = store.shared_snapshot_meta(token)
    if meta is None:
        raise HTTPException(status_code=404, detail="共享消息不存在")
    snapshot = store.get_shared_snapshot(token)
    if snapshot is None:
        raise HTTPException(status_code=403, detail="共享消息已过期或已撤销")
    return HTMLResponse(render_shared_message(snapshot))
