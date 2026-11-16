"""SQLAlchemy 基础：引擎、声明基类与通用工具（重建版 db 层）。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase

from app.core.config import Settings


def utc_now() -> datetime:
    """返回带时区的当前 UTC 时间，供模型默认值使用。

    返回：
        当前 UTC 时间。
    """
    return datetime.now(UTC)


def json_type() -> Any:
    """PostgreSQL 使用 JSONB，其它方言（如测试 SQLite）使用标准 JSON。

    返回：
        可跨方言的 JSON 列类型。
    """
    return JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    """所有 ORM 模型的声明基类。"""


def create_db_engine(settings: Settings) -> Engine:
    """创建进程级 SQLAlchemy 引擎（懒连接，首次使用才连库）。

    参数说明：
        settings: 项目配置，提供 database_url。
    返回：
        SQLAlchemy Engine。
    """
    return create_engine(settings.database_url, pool_pre_ping=True)
