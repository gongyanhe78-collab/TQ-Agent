"""审计日志助手：从请求上下文自动带 request_id/trace_id/ip 并写库。

阶段4：登录/登出/注册/角色变更/记忆治理等关键操作统一走 record_audit。
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from fastapi import Request
from app.observability.context import current_context


def record_audit(
    repository: Any,
    *,
    action: str,
    user_id: str | None = None,
    request: Request | None = None,
    target_type: str | None = None,
    target_id: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    """写一条审计日志；request 为空时只记录 user_id 与 action。

    参数说明：
        repository: AuditRepository 实例。
        action: 操作类型（login/logout/register/update_role/...）。
        user_id: 操作者用户编号。
        request: FastAPI 请求；用于提取 request_id 与客户端 IP。
        target_type/target_id: 操作对象类型与编号。
        detail: 额外结构化信息（如变更前后角色）。
    """
    if repository is None:
        return
    request_id = ""
    trace_id = ""
    ip = ""
    if request is not None:
        request_id = str(getattr(request.state, "request_id", "") or "")
        forwarded = str(request.headers.get("x-forwarded-for") or "")
        ip = forwarded.split(",")[0].strip() if forwarded else str(request.client.host if request.client else "")
    # T09：审计日志与日志/指标/Langfuse 通过同一 trace_id 关联；
    # 未启用埋点时 trace_id 为空（request_id 仍保留）。
    trace_id = current_context().trace_id or ""
    repository.add(
        audit_id=str(uuid4()),
        user_id=user_id,
        action=action,
        target_type=target_type,
        target_id=target_id,
        detail=detail or {},
        request_id=request_id or None,
        trace_id=trace_id or None,
        ip=ip or None,
    )


__all__ = ["record_audit"]
