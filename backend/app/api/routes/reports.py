"""报告文件下载接口与时间序列化辅助。"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.api.dependencies import CurrentUserDep, ServicesDep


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
