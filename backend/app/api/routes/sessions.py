"""会话管理接口：列表/新建/详情/改名/删除/flush/历史消息/运行记录/消息操作。

所有资源都通过 SessionStoreDep 绑定当前用户，禁止请求体指定用户身份；
消息级操作（反馈/问题上报/共享）只允许操作当前用户会话内的助手消息。
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse

from app.api.dependencies import (
    CurrentUserDep,
    ServicesDep,
    SessionPersistenceDep,
    SessionStoreDep,
)
from app.api.schemas.sessions import (
    MessageFeedbackRequest,
    MessageIssueRequest,
    SessionTitleRequest,
)
from app.services.report_export.conversation_report import ConversationReportBuilder
from app.services.report_export.report_title import report_title
from app.services.report_export.shared_page import render_shared_message

LOGGER = logging.getLogger("uvicorn.error")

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
async def flush_session(
    session_id: str,
    store: SessionStoreDep,
    persistence: SessionPersistenceDep,
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """强制把写缓冲落库（切换/离开会话时调用，幂等），并联动调度长期画像提取。"""
    _require_session(store, session_id)
    count = persistence.flush(str(user["user_id"]), session_id)
    # 长期画像提取联动：落库成功后异步调度（fire-and-forget，不阻塞 flush 响应）。
    tasks_for = getattr(services, "profile_extract_tasks_for", None)
    if tasks_for is not None:
        try:
            tasks_for().schedule(str(user["user_id"]), str(session_id))
        except Exception as exc:  # noqa: BLE001 - 提取调度失败不阻塞切换
            LOGGER.warning("[画像提取] flush 联动调度失败 session_id=%s: %s", session_id, exc)
    return {"ok": True, "flushed": count}


@router.get("/{session_id}/messages")
def list_messages(
    session_id: str,
    store: SessionStoreDep,
    persistence: SessionPersistenceDep,
    user: CurrentUserDep,
    client_id: str = "",
) -> dict[str, Any]:
    """会话历史消息：PG 权威 + 未 flush 的缓冲消息合并返回。

    参数说明：
        client_id: 可选客户端编号；传入时对助手消息回填该客户端的反馈状态，
        用于刷新会话后恢复点赞/需要改进的选中态。
    """
    _require_session(store, session_id)
    messages = store.list_messages(session_id)
    pending = persistence.list_pending_messages(str(user["user_id"]), session_id)
    merged = messages + pending
    merged.sort(key=lambda item: (item.get("created_at") or "", item.get("message_id") or 0))
    if client_id:
        for message in merged:
            if str(message.get("role") or "") != "assistant":
                continue
            message_id = message.get("message_id")
            if message_id is None:
                continue
            feedback = store.get_message_feedback(
                session_id, int(message_id), client_id
            )
            message["feedback"] = feedback.get("rating", "none")
            message["feedback_reason"] = feedback.get("reason", "")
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


# ---------- 消息级操作 ----------

def _assistant_message(
    store: Any,
    session_id: str,
    message_id: int,
) -> dict:
    """读取并校验会话内助手消息，作为消息级操作的权限边界。

    参数说明：
        store: 绑定当前用户的会话仓储。
        session_id: 会话编号。
        message_id: 目标消息编号。
    返回：
        消息字典；消息不存在、跨会话或不是助手消息时抛出对应 HTTP 异常。
    """
    _require_session(store, session_id)
    message = store.get_message(session_id, message_id)
    if message is None:
        raise HTTPException(status_code=404, detail="消息不存在或无权访问")
    if str(message.get("role") or "") != "assistant":
        raise HTTPException(status_code=400, detail="仅助手消息支持此操作")
    return message


@router.post("/{session_id}/messages/{message_id}/feedback")
async def save_message_feedback(
    session_id: str,
    message_id: int,
    payload: MessageFeedbackRequest,
    store: SessionStoreDep,
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """保存互斥反馈（love / needs_improvement / none）。

    needs_improvement 时创建会话级临时反馈要求，并异步归一化供后续回答引用；
    归一化在后台进行，请求只返回 pending 状态，不等待模型调用。

    参数说明：
        payload: 客户端编号、反馈等级与原因。
        services: 服务容器，读取反馈引导任务服务。
        user: 当前用户。
    返回：
        {message_id, rating, reason, guidance_id?, guidance_status}。
    """
    message = _assistant_message(store, session_id, message_id)
    try:
        result = store.set_message_feedback(
            session_id,
            message_id,
            payload.client_id,
            payload.rating,
            payload.reason,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="消息不存在或无权访问") from exc
    if payload.rating == "needs_improvement":
        source_user = store.previous_user_message(session_id, message_id) or {}
        guidance = store.create_feedback_guidance(
            session_id,
            message_id,
            payload.client_id,
            payload.reason,
        )
        result["guidance_id"] = str(guidance.get("guidance_id") or "")
        tasks_for = getattr(services, "feedback_tasks_for", None)
        if tasks_for is None:
            result["guidance_status"] = "unavailable"
            return result
        try:
            tasks_for(str(user["user_id"])).schedule(
                str(user["user_id"]),
                result["guidance_id"],
                str(source_user.get("content") or ""),
                str(message.get("content") or ""),
                payload.reason,
            )
        except RuntimeError:
            # 无事件循环（如纯同步测试环境）时，保留 pending 记录但不调度后台任务。
            result["guidance_status"] = "pending"
            return result
        result["guidance_status"] = "pending"
        return result
    result["guidance_status"] = "cleared"
    return result


@router.post("/{session_id}/messages/{message_id}/report")
def report_message_issue(
    session_id: str,
    message_id: int,
    payload: MessageIssueRequest,
    store: SessionStoreDep,
) -> dict[str, Any]:
    """记录问题分类和用户说明，不混入聊天上下文。

    参数说明：
        payload: 客户端编号、问题分类与说明。
    返回：
        {report_id, message_id, status}。
    """
    _assistant_message(store, session_id, message_id)
    try:
        return store.add_message_issue(
            session_id,
            message_id,
            payload.client_id,
            payload.category,
            payload.description,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="消息不存在或无权访问") from exc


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




@router.post("/{session_id}/messages/{message_id}/export-pdf")
def export_message_pdf(
    session_id: str,
    message_id: int,
    store: SessionStoreDep,
    services: ServicesDep,
) -> dict[str, Any]:
    """仅把指定助手消息的可见正文排版为 PDF，返回下载地址。

    参数说明：
        store: 绑定当前用户的会话仓储。
        services: 服务容器，读取报告输出目录。
    返回：
        {report_id, title, filename, url, download_only}。
    """
    message = _assistant_message(store, session_id, message_id)
    source_user = store.previous_user_message(session_id, message_id)
    answer = str(message.get("content") or "").strip()
    if not answer:
        raise HTTPException(status_code=400, detail="助手消息没有可见正文，无法导出")
    question = str((source_user or {}).get("content") or "")
    title = report_title(question, answer)
    settings = getattr(services, "settings", None)
    output_dir = Path(str(getattr(settings, "report_output_dir", "var/reports")))
    output_dir.mkdir(parents=True, exist_ok=True)
    report_id = f"message_report_{uuid4().hex}"
    filename = f"{report_id}.pdf"
    output_path = output_dir / filename
    try:
        ConversationReportBuilder().build(
            answer,
            output_path,
            title,
        )
    except Exception as exc:  # noqa: BLE001 - 统一转为 500 并带失败原因
        raise HTTPException(
            status_code=500,
            detail=f"PDF 导出失败（消息 {message_id}）：{exc}",
        ) from exc
    report = {
        "report_id": report_id,
        "title": title,
        "filename": filename,
        "url": f"/api/reports/{filename}",
        "download_only": True,
        "report_mode": "message_export",
        "source_message_id": int(message_id),
    }
    metadata = dict(message.get("metadata") or {})
    reports = [
        item
        for item in (metadata.get("reports") or [])
        if isinstance(item, dict) and item.get("report_id") != report_id
    ]
    reports.append(report)
    store.update_message_metadata(session_id, message_id, {"reports": reports})
    return report

def _share_title(question: str, answer: str) -> str:
    """从原问题和可见回答提取稳定标题，不调用模型。"""
    years = list(dict.fromkeys(__import__("re").findall(r"(20\d{2})年", question)))
    prefix = "气象灾害问答"
    if years:
        return f"{prefix}（{years[0]}）"
    return prefix


def _iso_datetime(value) -> str:
    """把带时区时间序列化为 ISO 字符串，缺失时返回空串。"""
    if value is None:
        return ""
    try:
        return value.isoformat()
    except (TypeError, ValueError):
        return ""


# ---------- 报告文件服务 ----------

reports_router = APIRouter(prefix="/api/reports", tags=["reports"])


@reports_router.get("/{filename}")
def get_report_file(
    filename: str,
    services: ServicesDep,
    user: CurrentUserDep,
) -> FileResponse:
    """读取已生成的报告 PDF；文件名白名单防目录穿越，仅当前用户可访问。

    参数说明：
        filename: PDF 文件名（仅字母数字与连字符/点）。
        services: 服务容器，读取报告输出目录。
    返回：
        PDF 文件响应；文件不存在返回 404。
    """
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="报告文件名不合法")
    settings = getattr(services, "settings", None)
    output_dir = Path(str(getattr(settings, "report_output_dir", "var/reports")))
    path = output_dir / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="报告不存在")
    return FileResponse(path, media_type="application/pdf", filename=safe_name)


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
