"""PostgreSQL Schema 初始化与查询。"""

from __future__ import annotations

from pathlib import Path

import psycopg
from alembic import command
from alembic.config import Config

from app.core.config import Settings


def build_alembic_config(settings: Settings) -> Config:
    """构造 Alembic 配置并注入数据库连接串。"""
    config_path = Path(settings.project_root) / "backend" / "alembic.ini"
    config = Config(str(config_path))
    config.set_main_option("sqlalchemy.url", settings.database_url.replace("%", "%%"))
    return config


def initialize_schema(settings: Settings) -> dict:
    """执行 Alembic 迁移到最新版本。

    参数说明：
        settings: 项目配置。
    返回：
        包含 status、revision 与 tables 的初始化结果。
    """
    command.upgrade(build_alembic_config(settings), "head")
    return {
        "status": "ok",
        "revision": "head",
        "tables": list_tables(settings),
    }


def list_tables(settings: Settings) -> list[str]:
    """列出 public schema 下的业务表。"""
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            """
            SELECT tablename
            FROM pg_tables
            WHERE schemaname = 'public'
            ORDER BY tablename
            """
        ).fetchall()
    return [row[0] for row in rows]


def list_columns(settings: Settings, table_name: str) -> list[str]:
    """列出指定业务表的列名。

    参数说明：
        settings: 项目配置。
        table_name: public schema 下的表名。
    """
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s
            ORDER BY ordinal_position
            """,
            (table_name,),
        ).fetchall()
    return [row[0] for row in rows]
