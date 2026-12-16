# -*- coding: utf-8 -*-
"""评测运行记录仓储：评测报告落库、趋势查询与历史导入。

说明：
- 评测容器/宿主机脚本评测完成后把 EvaluationReport 写 eval_runs；
- admin 评测趋势页经此仓储读库（兼容旧 JSONL 的字段结构）；
- import_jsonl 用于把 docs/evals/trends/*.jsonl 历史数据一次性导入。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.db.models import EvalRun


def _parse_iso(value: str | None) -> datetime | None:
    """把报告里的 ISO 时间字符串解析为带时区 datetime；失败返回 None。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (TypeError, ValueError):
        return None


def _utc_naive_key(value: datetime | None) -> str:
    """统一时间比较键：转 UTC 后去掉偏移（兼容 SQLite naive 与 PG aware 读回）。"""
    if value is None:
        return ""
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat()


def _iso_utc(value: datetime | None) -> str | None:
    """把 datetime 规范化为带 UTC 偏移的 ISO 字符串（naive 按 UTC 补偏移）。"""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _row_to_dict(row: EvalRun) -> dict[str, Any]:
    """把 ORM 行投影为前端兼容字典（字段对齐旧 JSONL 趋势行）。"""
    return {
        "id": row.id,
        "recorded_at": _iso_utc(row.recorded_at),
        "dataset_version": row.dataset_version,
        "git_commit": row.git_commit,
        "real_model": row.real_model,
        "mode": row.mode,
        "summary": dict(row.summary or {}),
        "failure_count": int(row.failure_count or 0),
        "gate_passed": row.gate_passed,
    }


def save_report(
    engine: Engine,
    report: dict[str, Any],
    *,
    mode: str = "golden",
    gate_passed: bool | None = None,
    report_json_path: str | None = None,
    report_md_path: str | None = None,
) -> dict[str, Any]:
    """把一份评测报告写入 eval_runs，返回写入后的行字典。

    参数说明：
        engine: SQLAlchemy 引擎。
        report: report_to_dict(EvaluationReport) 产物（含 summary/results/failures）。
        mode: 评测类型（golden / runtime-smoke / imported）。
        gate_passed: 门禁是否达标；未跑门禁为 None。
        report_json_path/report_md_path: 报告文件路径（可选）。
    """
    ended = _parse_iso(report.get("ended_at"))
    started = _parse_iso(report.get("started_at"))
    recorded_at = ended or started or datetime.now(timezone.utc)
    failures = report.get("failures") or []
    row = EvalRun(
        recorded_at=recorded_at,
        started_at=started,
        ended_at=ended,
        dataset_version=str(report.get("dataset_version") or "unknown"),
        dataset_sha256=str(report.get("dataset_sha256") or ""),
        git_commit=str(report.get("git_commit") or "unknown"),
        real_model=bool(report.get("real_model") or False),
        mode=str(mode or "golden"),
        summary=dict(report.get("summary") or {}),
        failure_count=len(failures) if isinstance(failures, list) else 0,
        gate_passed=gate_passed,
        report=dict(report),
        report_json_path=report_json_path,
        report_md_path=report_md_path,
    )
    with Session(engine) as session:
        session.add(row)
        session.commit()
        session.refresh(row)
        return _row_to_dict(row)


def list_recent(engine: Engine, limit: int = 50) -> list[dict[str, Any]]:
    """返回最近 limit 条评测记录（按 recorded_at 倒序）。

    参数说明：
        engine: SQLAlchemy 引擎。
        limit: 返回条数上限。
    """
    limit = max(1, min(int(limit or 50), 500))
    with Session(engine) as session:
        rows = session.scalars(
            select(EvalRun).order_by(EvalRun.recorded_at.desc()).limit(limit)
        )
        return [_row_to_dict(row) for row in rows]


def import_jsonl(engine: Engine, path: Path) -> int:
    """把 docs/evals/trends/*.jsonl 历史记录导入 eval_runs（幂等）。

    按 (recorded_at, dataset_version) 查重，已存在则跳过。

    参数说明：
        engine: SQLAlchemy 引擎。
        path: JSONL 文件路径。
    返回：
        本次新增导入条数。
    """
    if not Path(path).is_file():
        return 0
    imported = 0
    with Session(engine) as session:
        existing = {
            (_utc_naive_key(row.recorded_at), str(row.dataset_version))
            for row in session.scalars(
                select(EvalRun).where(EvalRun.mode == "imported")
            )
        }
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            recorded_at = _parse_iso(str(entry.get("recorded_at") or ""))
            if recorded_at is None:
                continue
            dataset_version = str(entry.get("dataset_version") or "unknown")
            if (_utc_naive_key(recorded_at), dataset_version) in existing:
                continue
            summary = dict(entry.get("summary") or {})
            failures = entry.get("failures") or []
            row = EvalRun(
                recorded_at=recorded_at,
                dataset_version=dataset_version,
                git_commit=str(entry.get("git_commit") or "unknown"),
                real_model=bool(entry.get("real_model") or False),
                mode="imported",
                summary=summary,
                failure_count=len(failures) if isinstance(failures, list) else int(entry.get("failure_count") or 0),
                report={
                    "dataset_version": dataset_version,
                    "git_commit": str(entry.get("git_commit") or "unknown"),
                    "real_model": bool(entry.get("real_model") or False),
                    "summary": summary,
                },
            )
            session.add(row)
            existing.add((_utc_naive_key(recorded_at), dataset_version))
            imported += 1
        session.commit()
    return imported


__all__ = ["save_report", "list_recent", "import_jsonl"]