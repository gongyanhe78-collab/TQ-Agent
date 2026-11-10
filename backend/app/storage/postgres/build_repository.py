"""构建任务状态读写。"""

from __future__ import annotations

import uuid

import psycopg

from app.core.config import Settings


def create_build_task(settings: Settings, source_pdf: str) -> str:
    """创建一个构建任务，返回 task_id。"""
    task_id = str(uuid.uuid4())
    with psycopg.connect(settings.postgres_dsn) as connection:
        connection.execute(
            """
            INSERT INTO build_task
                (task_id, source_pdf, status, case_count, started_at)
            VALUES (%s, %s, 'pending', 0, now())
            """,
            (task_id, source_pdf),
        )
    return task_id


def update_build_task(
    settings: Settings,
    task_id: str,
    status: str,
    case_count: int | None = None,
    error: str | None = None,
) -> None:
    """更新构建任务状态；done/failed 时写入完成时间。"""
    finished = status in {"done", "failed"}
    with psycopg.connect(settings.postgres_dsn) as connection:
        connection.execute(
            """
            UPDATE build_task
            SET status = %s,
                case_count = COALESCE(%s, case_count),
                error = %s,
                finished_at = CASE WHEN %s THEN now() ELSE finished_at END
            WHERE task_id = %s
            """,
            (status, case_count, error, finished, task_id),
        )
