"""综合分析主页 HTTP 路由（独立于聊天链路）。

提供综合总览/区域/极值/矩阵/预警反馈/时间轴/图件画廊/月报 PDF 接口，
全部只读（除月报 PDF 生成临时文件）；统一走登录态与异常兜底。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from app.api.dependencies import CurrentUserDep, ServicesDep
from app.api.schemas.dashboard import (
    gallery_month_param,
    limit_param,
    month_param,
    page_param,
    page_size_param,
)
from app.services.dashboard.dashboard_service import DashboardService

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


def _service(container: Any) -> DashboardService:
    """从服务容器读取 settings 并构造仪表盘服务（进程内轻量无状态）。"""
    settings = getattr(container, "settings", None)
    if settings is None:
        raise HTTPException(status_code=503, detail="应用服务尚未就绪")
    return DashboardService(settings)


def _error(exc: Exception, prefix: str) -> HTTPException:
    """统一把内部异常转为 500 并带原因。"""
    return HTTPException(status_code=500, detail=f"{prefix}：{exc}")


@router.get("/overview")
def overview(
    request: Request,
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """综合总览：资产 KPI + 月度过程 + 灾种分布 + 命中率趋势。"""
    try:
        return _service(services).get_overview()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "综合总览查询失败") from exc


@router.get("/region-heat")
def region_heat(
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """各市受灾热度（点名过程数，排除全省覆盖）。"""
    try:
        return _service(services).get_region_heat()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "区域热度查询失败") from exc


@router.get("/extremes")
def extremes(
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """极值榜单：极大风速/最低温/最高温/最大降水 TOP5。"""
    try:
        return _service(services).get_extremes()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "极值榜单查询失败") from exc


@router.get("/region-matrix")
def region_matrix(
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """灾种×城市矩阵。"""
    try:
        return _service(services).get_region_matrix()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "区域矩阵查询失败") from exc


@router.get("/warnings/overview")
def warning_overview(
    services: ServicesDep,
    user: CurrentUserDep,
    month: str = Depends(month_param),
) -> dict[str, Any]:
    """月度预警反馈汇总（发布/命中/空报/漏报过程数/命中率）。"""
    try:
        return _service(services).get_warning_overview(month)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "月度预警汇总查询失败") from exc


@router.get("/warnings/heatmap")
def warning_heatmap(
    services: ServicesDep,
    user: CurrentUserDep,
    month: str = Depends(month_param),
) -> dict[str, Any]:
    """市×逐日 预警/实况 对照热力图。"""
    try:
        return _service(services).get_warning_heatmap(month)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "预警热力图查询失败") from exc


@router.get("/warnings/detail")
def warning_detail(
    services: ServicesDep,
    user: CurrentUserDep,
    month: str = Depends(month_param),
    page: int = Depends(page_param),
    page_size: int = Depends(page_size_param),
) -> dict[str, Any]:
    """前中后对比明细（分页）。"""
    try:
        return _service(services).get_warning_detail(month, page, page_size)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "预警明细查询失败") from exc


@router.get("/warnings/trend")
def warning_trend(
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """预警命中率趋势（按月）。"""
    try:
        return _service(services).get_warning_trend()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "预警趋势查询失败") from exc


@router.get("/timeline")
def timeline(
    services: ServicesDep,
    user: CurrentUserDep,
) -> dict[str, Any]:
    """过程时间轴（甘特图 + 过程清单）。"""
    try:
        return _service(services).get_timeline()
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "过程时间轴查询失败") from exc


@router.get("/gallery")
def gallery(
    services: ServicesDep,
    user: CurrentUserDep,
    month: str | None = Depends(gallery_month_param),
    limit: int = Depends(limit_param),
) -> dict[str, Any]:
    """图件画廊（含 MinIO 预签名 URL）。"""
    try:
        return _service(services).get_gallery(month=month, limit=limit)
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "图件画廊查询失败") from exc


@router.post("/monthly-report")
def monthly_report(
    services: ServicesDep,
    user: CurrentUserDep,
    month: str = Depends(month_param),
) -> dict[str, Any]:
    """生成月度预警反馈月报 PDF，返回下载元信息。"""
    try:
        report = _service(services).export_monthly_report(month)
        settings = getattr(services, "settings", None)
        output_dir = Path(str(getattr(settings, "report_output_dir", "var/reports")))
        filename = report["filename"]
        report["url"] = f"/api/dashboard/monthly-report/{filename}"
        report["download_only"] = True
        return report
    except HTTPException:
        raise
    except Exception as exc:
        raise _error(exc, "月报 PDF 导出失败") from exc


@router.get("/monthly-report/{filename}")
def get_monthly_report(
    filename: str,
    services: ServicesDep,
    user: CurrentUserDep,
) -> FileResponse:
    """下载已生成的月报 PDF 文件。"""
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="月报文件名不合法")
    settings = getattr(services, "settings", None)
    output_dir = Path(str(getattr(settings, "report_output_dir", "var/reports")))
    path = output_dir / safe_name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="月报不存在")
    return FileResponse(path, media_type="application/pdf", filename=safe_name)
