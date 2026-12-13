"""综合分析主页仪表盘服务：编排聚合读侧与判定引擎，组装 API 响应。

职责：
    1. 综合总览/区域/极值/矩阵等聚合数据直接读 dashboard_repository；
    2. 预警反馈（月度汇总/热力图/明细/趋势）走判定引擎；
    3. 图件画廊生成 MinIO 预签名 URL；
    4. 月报导出为 PDF（复用 ConversationReportBuilder）。
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.services.dashboard import verification
from app.services.report_export.conversation_report import ConversationReportBuilder
from app.storage.minio.objects import presigned_get_url
from app.storage.postgres import dashboard_repository
from app.storage.postgres.dashboard_repository import gallery_items


class DashboardService:
    """综合分析主页服务。

    参数说明：
        settings: 项目配置，用于 psycopg 连接与 MinIO 预签名。
    """

    def __init__(self, settings: Settings) -> None:
        """初始化仪表盘服务。"""
        self.settings = settings

    # ---------- 综合总览 ----------

    def get_overview(self) -> dict[str, Any]:
        """综合总览：资产 KPI + 月度过程 + 灾种分布 + 命中率趋势。

        返回：
            {assets, monthly_cases, disasters, trend}。
        """
        assets = dashboard_repository.asset_counts(self.settings)
        warnings = dashboard_repository.warnings_all(self.settings)
        cases = dashboard_repository.cases_all(self.settings)
        # 月度过程数量（按月分组计数）。
        monthly_counts: dict[str, int] = {}
        for case in cases:
            start = case.get("start_date")
            if start is None:
                continue
            month = start.strftime("%Y-%m") if hasattr(start, "strftime") else str(start)[:7]
            monthly_counts[month] = monthly_counts.get(month, 0) + 1
        monthly_cases = [
            {"month": month, "count": count}
            for month, count in sorted(monthly_counts.items())
        ]
        # 灾种分布（TOP8）。
        disaster_counts: dict[str, int] = {}
        for case in cases:
            for disaster in case.get("disasters", []):
                disaster_counts[disaster] = disaster_counts.get(disaster, 0) + 1
        disasters = [
            {"name": name, "count": count}
            for name, count in sorted(
                disaster_counts.items(), key=lambda item: (-item[1], item[0])
            )[:8]
        ]
        trend = verification.trend_verification(warnings, cases)
        return {
            "assets": assets,
            "monthly_cases": monthly_cases,
            "disasters": disasters,
            "trend": trend,
        }

    def get_region_heat(self) -> dict[str, Any]:
        """各市受灾热度（点名过程数，排除全省覆盖）。

        返回：
            {cities: [{name, named_count}]}。
        """
        return {
            "cities": dashboard_repository.city_named_counts(self.settings),
        }

    def get_extremes(self) -> dict[str, Any]:
        """极值榜单：极大风速/最低温/最高温/最大降水 TOP5。

        返回：
            {groups: [{metric, name, unit, items}]}。
        """
        groups = [
            dashboard_repository.extreme_top(self.settings, code, limit=5)
            for code in dashboard_repository.EXTREME_METRICS
        ]
        return {"groups": groups}

    def get_region_matrix(self) -> dict[str, Any]:
        """灾种×城市矩阵。

        返回：
            {disasters, matrix}。
        """
        return dashboard_repository.disaster_city_matrix(self.settings)

    # ---------- 预警反馈 ----------

    def get_warning_overview(self, month: str) -> dict[str, Any]:
        """月度预警反馈汇总。

        参数说明：
            month: 月份（YYYY-MM）。
        返回：
            {month, issued, hit, false_alarm, miss, hit_rate}。
        """
        warnings = dashboard_repository.warnings_all(self.settings)
        cases = dashboard_repository.cases_all(self.settings)
        return verification.monthly_verification(month, warnings, cases)

    def get_warning_heatmap(self, month: str) -> dict[str, Any]:
        """市×逐日 预警/实况 对照热力图。

        参数说明：
            month: 月份（YYYY-MM）。
        返回：
            {month, days, matrix}。
        """
        warnings = dashboard_repository.warnings_all(self.settings)
        cases = dashboard_repository.cases_all(self.settings)
        return verification.heatmap_verification(month, warnings, cases)

    def get_warning_detail(
        self,
        month: str,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """前中后对比明细（分页）。

        参数说明：
            month: 月份（YYYY-MM）。
            page: 页码，从 1 开始。
            page_size: 每页条数。
        返回：
            {total, page, page_size, items}。
        """
        warnings = dashboard_repository.warnings_all(self.settings)
        cases = dashboard_repository.cases_all(self.settings)
        items = verification.detail_verification(month, warnings, cases)
        total = len(items)
        start = max(0, (page - 1) * page_size)
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": items[start:start + page_size],
        }

    def get_warning_trend(self) -> dict[str, Any]:
        """预警命中率趋势（按月）。

        返回：
            {trend: [{month, issued, hit, false_alarm, miss, hit_rate}]}。
        """
        warnings = dashboard_repository.warnings_all(self.settings)
        cases = dashboard_repository.cases_all(self.settings)
        return {"trend": verification.trend_verification(warnings, cases)}

    # ---------- 过程时间轴与图件 ----------

    def get_timeline(self) -> dict[str, Any]:
        """过程时间轴：甘特图数据 + 过程清单。

        返回：
            {cases: [{case_id, case_code, title, start, end, disasters, regions}]}。
        """
        cases = dashboard_repository.cases_all(self.settings)
        items = []
        for case in cases:
            start = case.get("start_date")
            end = case.get("end_date") or start
            items.append(
                {
                    "case_id": case["case_id"],
                    "case_code": case["case_code"],
                    "title": case["title"],
                    "start": start.isoformat() if hasattr(start, "isoformat") else str(start)[:10],
                    "end": end.isoformat() if hasattr(end, "isoformat") else str(end)[:10],
                    "disasters": case.get("disasters", []),
                    "regions": case.get("regions", []),
                }
            )
        return {"cases": items}

    def get_gallery(self, month: str | None = None, limit: int = 60) -> dict[str, Any]:
        """图件画廊：图件元数据 + MinIO 预签名 URL。

        参数说明：
            month: 月份过滤（YYYY-MM）；None 返回全部。
            limit: 最大返回条数。
        返回：
            {items: [{image_id, type, caption, case_id, case_title, url}]}。
        """
        rows = gallery_items(self.settings, month=month, limit=limit)
        items = []
        for row in rows:
            url = ""
            if row.get("minio_bucket") and row.get("minio_object"):
                try:
                    url = presigned_get_url(
                        self.settings,
                        str(row["minio_bucket"]),
                        str(row["minio_object"]),
                    )
                except Exception:  # noqa: BLE001 - 单张图签名失败不阻塞画廊
                    url = ""
            items.append(
                {
                    "image_id": str(row["image_id"]),
                    "type": row["image_type"] or "",
                    "caption": row["caption"] or "",
                    "case_id": str(row["case_id"] or ""),
                    "case_title": row["case_title"] or "",
                    "url": url,
                }
            )
        return {"items": items}

    # ---------- 月报 PDF ----------

    def export_monthly_report(self, month: str) -> dict[str, Any]:
        """导出月度预警反馈月报 PDF。

        参数说明：
            month: 月份（YYYY-MM）。
        返回：
            {filename, title, report_id}；生成失败抛出 RuntimeError。
        """
        overview = self.get_warning_overview(month)
        heatmap = self.get_warning_heatmap(month)
        detail = self.get_warning_detail(month, page=1, page_size=100)
        markdown = _build_monthly_report_markdown(month, overview, heatmap, detail)
        title = f"{month} 月度气象预警反馈月报"
        output_dir = Path(str(self.settings.report_output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        report_id = f"monthly_report_{month.replace('-', '')}_{datetime.now().strftime('%H%M%S')}"
        filename = f"{report_id}.pdf"
        output_path = output_dir / filename
        ConversationReportBuilder().build(markdown, output_path, title)
        return {
            "report_id": report_id,
            "title": title,
            "filename": filename,
        }


def _build_monthly_report_markdown(
    month: str,
    overview: dict[str, Any],
    heatmap: dict[str, Any],
    detail: dict[str, Any],
) -> str:
    """把月度预警反馈数据排版为 Markdown 正文（供 PDF 渲染）。

    参数说明：
        month: 月份（YYYY-MM）。
        overview: 月度汇总（issued/hit/false_alarm/miss/hit_rate）。
        heatmap: 市×逐日热力图（days/matrix）。
        detail: 前中后明细（items）。
    返回：
        Markdown 文本。
    """
    lines: list[str] = []
    lines.append(f"# {month} 月度气象预警反馈月报")
    lines.append("")
    lines.append("## 一、月度汇总")
    lines.append("")
    lines.append(
        f"- 发布预警：**{overview['issued']}** 期"
        f"　命中：**{overview['hit']}** 期"
        f"　空报：**{overview['false_alarm']}** 期"
        f"　漏报过程：**{overview['miss']}** 个"
        f"　命中率：**{overview['hit_rate']}%**"
    )
    lines.append("")
    lines.append("## 二、市 × 逐日 预警/实况 对照")
    lines.append("")
    lines.append("| 市 \ 日 | " + " | ".join(day[5:] for day in heatmap["days"]) + " |")
    lines.append("| --- | " + " | ".join("---" for _ in heatmap["days"]) + " |")
    result_label = {
        "hit": "命中",
        "partial": "部分",
        "warning": "预警",
        "actual": "实况",
        "none": "—",
    }
    for city, row in heatmap["matrix"].items():
        cells = [result_label.get(row.get(day, "none"), "—") for day in heatmap["days"]]
        lines.append("| " + city + " | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 三、前中后对比明细")
    lines.append("")
    if not detail["items"]:
        lines.append("当月无预警记录。")
    else:
        for item in detail["items"]:
            warning = item["warning"]
            case = item["case"]
            result = "命中" if item["result"] == "hit" else "空报"
            lines.append(f"### {warning['warning_type']}{warning['level']}预警（{warning['issue_time']}）")
            lines.append(f"- 预警区域：{warning['area_text']}")
            if case:
                lines.append(
                    f"- 对应过程：{case['title']}（{case['start_date']} ~ {case['end_date']}）"
                    f"　灾种：{'、'.join(case['disasters']) or '—'}"
                )
            else:
                lines.append("- 对应过程：无关联过程")
            lines.append(f"- 反馈判定：**{result}**")
            lines.append("")
    return "\n".join(lines)
