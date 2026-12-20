"""PostgreSQL 写入仓储共用的字段处理工具。"""

from __future__ import annotations

from typing import Any


def clip_text(value: Any, limit: int) -> Any:
    """截断数据库定长文本字段，避免超长输入中断整批构建。"""
    return value[:limit] if isinstance(value, str) and value else value
