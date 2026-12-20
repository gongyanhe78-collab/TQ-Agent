"""消息级操作接口：反馈保存、问题上报与单条回答 PDF 导出。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.api.dependencies import CurrentUserDep, ServicesDep, SessionStoreDep
from app.api.schemas.sessions import MessageFeedbackRequest, MessageIssueRequest
from app.services.report_export.conversation_report import ConversationReportBuilder
from app.services.report_export.report_title import report_title

# 不设置前缀，由 sessions.router include 后挂载在 /api/sessions 下。
router = APIRouter(tags=["sessions"])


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
    from app.api.routes.sessions import _require_session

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
