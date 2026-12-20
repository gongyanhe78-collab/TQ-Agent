"""把会话中已展示的 Markdown 回答排版为 A4 PDF（纯 Python，可离线）。

渲染后端按可用性自动选择：
1. 本机 Edge/Chrome headless（与聊天页面共享 HTML/CSS 语义，本地开发优先）；
2. reportlab 纯 Python 排版（容器/无浏览器环境兜底，内置中文 CID 字体）。

不读取证据、图片或隐藏分析字段，只排版页面可见正文。
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.services.report_export.report_pdf import (
    _build_with_browser,
    _build_with_reportlab,
    _find_edge,
)

LOGGER = logging.getLogger("uvicorn.error")


class ConversationReportBuilder:
    """把单条助手回答的 Markdown 正文排版为 PDF。

    参数说明：
        report_title: 报告标题。
        progress_callback: 可选进度回调（percent, message）。
    """

    def __init__(self) -> None:
        """初始化渲染器，不预加载第三方库。"""
        self._reportlab_available: bool | None = None

    def build(
        self,
        answer: str,
        output_path: Path,
        report_title: str,
        progress_callback=None,
    ) -> Path:
        """按照回答原始顺序排版一次，禁止补充或改写正文。

        参数说明：
            answer: 助手回答 Markdown 正文。
            output_path: 输出 PDF 路径。
            report_title: 报告标题。
        返回：
            生成的 PDF 路径。
        抛出：
            ValueError: 回答为空。
            RuntimeError: 所有渲染后端均不可用或渲染失败。
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        title = str(report_title or "气象灾害分析报告").strip()
        content = str(answer or "").strip()
        if not content:
            raise ValueError("上一轮页面回答为空，无法生成简易报告")

        edge_path = _find_edge()
        if edge_path:
            try:
                return _build_with_browser(
                    content, output_path, title, progress_callback, edge_path
                )
            except Exception as exc:  # noqa: BLE001 - 浏览器渲染失败时回退纯 Python
                LOGGER.warning("浏览器 PDF 渲染失败，回退 reportlab：%s", exc)

        if self._reportlab_available is not False:
            try:
                return _build_with_reportlab(
                    content, output_path, title, progress_callback
                )
            except Exception as exc:  # noqa: BLE001 - 统一转为报告导出失败
                LOGGER.warning("reportlab 渲染失败：%s", exc)
                self._reportlab_available = False
                raise RuntimeError(f"PDF 渲染失败：{exc}") from exc
        raise RuntimeError("没有可用的 PDF 渲染后端（浏览器与 reportlab 均不可用）")
