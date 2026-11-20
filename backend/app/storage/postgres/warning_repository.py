"""预警与预警-个例关联的 PostgreSQL 写入仓库（幂等）。

设计：
    1. 重建单个 PDF 时先按 source_pdf 删除旧预警（case_warning 随外键级联删除），
       再幂等写入，保证重复构建不产生重复记录；
    2. 预警幂等键：(issue_time, warning_type, level, variant)；同键复用已有 warning_id；
    3. 无明确发布时间的预警用报告月 1 日 00:00 占位（warning.issue_time NOT NULL），
       标记 is_attached=False，不参与个例关联。
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import psycopg

from app.core.config import Settings
from app.domain.models import CaseWarning, Warning


def delete_warnings_by_source_pdf(settings: Settings, source_pdf: str) -> int:
    """删除某个源 PDF 的全部预警（case_warning 随外键级联清理）。

    参数说明：
        settings: 项目配置。
        source_pdf: 来源 PDF 文件名。
    返回：
        删除的预警记录数。
    """
    with psycopg.connect(settings.postgres_dsn) as connection:
        cursor = connection.execute(
            "DELETE FROM warning WHERE source_pdf = %s",
            (source_pdf,),
        )
        deleted = cursor.rowcount
    return int(deleted)


def insert_warnings(
    settings: Settings,
    warnings: list[Warning],
) -> dict[tuple, str]:
    """幂等写入预警表，返回 (issue_time_iso, type, level, variant) -> warning_id。

    参数说明：
        settings: 项目配置。
        warnings: 待写入的预警列表。
    返回：
        预警幂等键到 warning_id 的映射，供关联写入使用。
    """
    mapping: dict[tuple, str] = {}
    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            for warning in warnings:
                key = _warning_key(warning)
                if key in mapping:
                    continue
                issue_time = _effective_issue_time(warning)
                variant = _clip(warning.variant, 32)
                area_text = _clip(warning.area_text, 500)
                # 幂等：同键已存在则复用，否则新增。
                cursor.execute(
                    "SELECT warning_id::text FROM warning "
                    "WHERE issue_time = %s AND warning_type = %s "
                    "AND level = %s AND COALESCE(variant, '') = COALESCE(%s, '')",
                    (issue_time, warning.warning_type, warning.level, variant),
                )
                row = cursor.fetchone()
                if row:
                    warning_id = str(row[0])
                    mapping[key] = warning_id
                    mapping.setdefault(
                        (issue_time.isoformat(), warning.warning_type, warning.level, ""),
                        warning_id,
                    )
                    continue
                warning_id = str(uuid.uuid4())
                cursor.execute(
                    """
                    INSERT INTO warning
                        (warning_id, issue_time, warning_type, level, variant,
                         area_text, content, source_pdf, month_report, is_attached)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        warning_id,
                        issue_time,
                        warning.warning_type,
                        warning.level,
                        variant,
                        area_text,
                        _clip(warning.content, 2000),
                        _clip(warning.source_pdf, 255),
                        _clip(warning.month_report, 32),
                        bool(warning.is_attached),
                    ),
                )
                mapping[key] = warning_id
                # 兼容关联侧：CaseWarning 不携带 variant，写入不含 variant 的键，
                # 保证带（变更）等标记的预警也能被 link_case_warnings 命中。
                mapping.setdefault(
                    (issue_time.isoformat(), warning.warning_type, warning.level, ""),
                    warning_id,
                )
    return mapping


def link_case_warnings(
    settings: Settings,
    links: list[CaseWarning],
    warning_ids: dict[tuple, str],
) -> int:
    """把预警-个例关联写入 case_warning（幂等，含 phase）。

    参数说明：
        settings: 项目配置。
        links: 关联列表（含 case_id、预警键信息与 phase）。
        warning_ids: insert_warnings 返回的预警键到 warning_id 映射。
    返回：
        写入或更新的关联条数。
    """
    written = 0
    linked_warning_ids: list[str] = []
    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            for link in links:
                if not link.case_id:
                    continue
                warning_id = warning_ids.get(_case_warning_key(link))
                if warning_id is None:
                    continue
                cursor.execute(
                    """
                    INSERT INTO case_warning
                        (case_id, warning_id, relation, phase, confidence)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (case_id, warning_id) DO UPDATE
                    SET relation = EXCLUDED.relation,
                        phase = EXCLUDED.phase,
                        confidence = EXCLUDED.confidence
                    """,
                    (
                        str(link.case_id),
                        warning_id,
                        _clip(link.relation, 16),
                        _clip(link.phase, 16),
                        link.confidence,
                    ),
                )
                written += 1
                linked_warning_ids.append(warning_id)
            if linked_warning_ids:
                cursor.execute(
                    "UPDATE warning SET is_attached = TRUE "
                    "WHERE warning_id::text = ANY(%s)",
                    (linked_warning_ids,),
                )
    return written


def _warning_key(warning: Warning) -> tuple:
    """预警幂等键：(issue_time, type, level, variant)。"""
    issue_time = _effective_issue_time(warning)
    return (issue_time.isoformat(), warning.warning_type, warning.level, warning.variant or "")


def _case_warning_key(link: CaseWarning) -> tuple:
    """关联查询键：与 _warning_key 对齐。"""
    issue_time = link.issue_time
    if issue_time is None:
        # 无时间的关联不会出现（associate_warnings_to_cases 已过滤）。
        issue_time = datetime(2000, 1, 1)
    return (issue_time.isoformat(), link.warning_type, link.level, "")


def _effective_issue_time(warning: Warning) -> datetime:
    """无明确发布时间的预警用报告月 1 日 00:00 占位。"""
    if warning.issue_time is not None:
        return warning.issue_time
    if warning.month_report and len(warning.month_report) >= 7:
        try:
            year, month = int(warning.month_report[:4]), int(warning.month_report[5:7])
            return datetime(year, month, 1)
        except ValueError:
            pass
    return datetime(2000, 1, 1)


def _clip(value: Any, limit: int) -> Any:
    """截断数据库定长字段，避免超长输入中断整批构建。"""
    return value[:limit] if isinstance(value, str) and value else value