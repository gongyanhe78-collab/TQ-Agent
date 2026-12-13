"""综合分析主页接口参数模型与校验。"""

from __future__ import annotations

import re
from typing import Literal

from fastapi import HTTPException, Query

# 月份参数格式：YYYY-MM（如 2025-03）。
_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def month_param(
    month: str = Query(..., description="月份，格式 YYYY-MM，如 2025-03。"),
) -> str:
    """校验并返回月份参数；非法格式返回 400。

    参数说明：
        month: 查询参数 month。
    返回：
        校验通过的 YYYY-MM 字符串。
    抛出：
        HTTPException: 月份格式非法时 400。
    """
    if not _MONTH_RE.match(month or ""):
        raise HTTPException(
            status_code=400,
            detail=f"月份参数非法：{month}，应为 YYYY-MM 格式",
        )
    return month


def page_param(
    page: int = Query(1, ge=1, description="页码，从 1 开始。"),
) -> int:
    """校验分页页码（>=1）。"""
    return page


def page_size_param(
    page_size: int = Query(20, ge=1, le=200, description="每页条数。"),
) -> int:
    """校验分页每页条数（1~200）。"""
    return page_size


def limit_param(
    limit: int = Query(60, ge=1, le=500, description="最大返回条数。"),
) -> int:
    """校验画廊等接口的返回条数上限。"""
    return limit


def gallery_month_param(
    month: str | None = Query(None, description="月份过滤，格式 YYYY-MM。"),
) -> str | None:
    """校验画廊可选月份；None 表示不过滤。"""
    if month is None or month == "":
        return None
    if not _MONTH_RE.match(month):
        raise HTTPException(
            status_code=400,
            detail=f"月份参数非法：{month}，应为 YYYY-MM 格式",
        )
    return month
