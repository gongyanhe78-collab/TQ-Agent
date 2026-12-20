"""黄金评测真实模型执行器、评测用户准备与数据库已知 ID 读取。"""

from __future__ import annotations

import time
from typing import Any

from .schemas.dataset import EvaluationCaseResult, GoldenCase

EVAL_USER_ID = "00000000-0000-0000-0000-0000000000e1"
EVAL_USERNAME = "__phase2_eval__"


def _load_known_case_codes() -> set[str] | None:
    """从 PG 权威数据加载个例编码集合；数据库不可用时返回 None（跳过检查）。"""
    try:
        from app.core.config import Settings
        from app.services.query.models import QueryFilters
        from app.storage.postgres.query_repository import find_cases

        settings = Settings.from_env()
        rows = find_cases(settings, QueryFilters(), limit=200)
        return {str(row.get("case_code") or "") for row in rows if row.get("case_code")}
    except Exception as exc:  # noqa: BLE001 - 数据库不可用时降级跳过
        print(f"警告：无法读取 PG 个例编码，跳过引用完整性检查（{exc}）")
        return None


def _load_known_chunk_ids() -> set[str] | None:
    """从 PG 文本块表加载 chunk_id 集合；数据库不可用时返回 None。"""
    try:
        from sqlalchemy import text

        from app.core.config import Settings
        from app.db.base import create_db_engine

        engine = create_db_engine(Settings.from_env())
        with engine.connect() as connection:
            rows = connection.execute(text("SELECT chunk_id FROM text_chunk"))
            return {str(row[0]) for row in rows if row[0]}
    except Exception as exc:  # noqa: BLE001 - 数据库不可用时降级跳过
        print(f"警告：无法读取 PG text_chunk，跳过 chunk 完整性检查（{exc}）")
        return None


def _is_abstained(response: dict[str, Any]) -> bool:
    """判断回答是否明确拒答或无结果，而不是只检查空字符串。"""
    answer = str(response.get("answer") or "").strip()
    if not answer:
        return True
    if str(response.get("llm_status") or "") in {
        "no_evidence",
        "not_found",
        "empty",
    }:
        return True
    markers = ("没有", "未找到", "无法", "暂无", "无相关", "未检索到")
    return any(marker in answer for marker in markers)


def _ensure_eval_user(container: Any) -> str:
    """确保真实评测使用 PG 中存在的专用用户，避免 anonymous FK 失败。"""
    from datetime import UTC, datetime

    from app.db.repositories import AuthRepository

    repository = AuthRepository(container.engine)
    existing = repository.get_user_by_username(EVAL_USERNAME)
    if existing is not None:
        return str(existing["user_id"])
    repository.create_user(
        user_id=EVAL_USER_ID,
        username=EVAL_USERNAME,
        password_hash="$argon2id$v=19$m=65536,t=3,p=4$eval$not-used",
        role="user",
        now=datetime.now(UTC),
    )
    return EVAL_USER_ID


def _real_runner_factory(container: Any, user_id: str) -> Any:
    """构造真实模型执行器：调用 Supervisor 全链路并快照结果。

    参数说明：
        container: ServiceContainer 组合根。
        user_id: 真实评测专用用户编号。
    返回：
        callable(case, seed) -> EvaluationCaseResult。
    """

    def run_real(case: GoldenCase, seed: int = 0) -> EvaluationCaseResult:
        """执行一次真实模型回答并规范化结果。"""
        started = time.perf_counter()
        try:
            session_id: str | None = None
            for setup_question in case.conversation_setup:
                setup_response = container.supervisor.answer(
                    setup_question,
                    top_k=int(case.top_k or 10),
                    session_id=session_id,
                    user_id=user_id,
                )
                session_id = str(setup_response.get("session_id") or "") or None
            response = container.supervisor.answer(
                case.question,
                top_k=int(case.top_k or 10),
                session_id=session_id,
                user_id=user_id,
            )
            return EvaluationCaseResult(
                case_id=case.case_id,
                category=str(case.category),
                question=case.question,
                expected_route=str(case.expected_route),
                expected_case_codes=list(case.expected_case_codes),
                expected_chunk_ids=list(case.expected_chunk_ids),
                expected_chunk_types=list(case.expected_chunk_types),
                required_facts=list(case.required_facts),
                forbidden_claims=list(case.forbidden_claims),
                actual_route=str(response.get("route") or ""),
                actual_case_codes=[
                    str(item.get("case_code") or item.get("case_id") or "")
                    for item in response.get("cases") or []
                ],
                actual_chunk_ids=[
                    str(item.get("chunk_id") or "") for item in response.get("chunks") or []
                ],
                answer=str(response.get("answer") or ""),
                contexts=[
                    "\n".join(
                        str(part or "").strip()
                        for part in (
                            item.get("title"),
                            item.get("text"),
                        )
                        if str(part or "").strip()
                    )
                    for item in response.get("chunks") or []
                ],
                cited_evidence_ids=[
                    str(item.get("citation_id") or "")
                    for item in response.get("citations") or []
                ],
                no_result=not (response.get("cases") or response.get("chunks")),
                abstained=_is_abstained(response),
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:  # noqa: BLE001 - 单例失败需记录继续
            return EvaluationCaseResult(
                case_id=case.case_id,
                category=str(case.category),
                question=case.question,
                expected_route=str(case.expected_route),
                expected_case_codes=list(case.expected_case_codes),
                expected_chunk_ids=list(case.expected_chunk_ids),
                expected_chunk_types=list(case.expected_chunk_types),
                required_facts=list(case.required_facts),
                forbidden_claims=list(case.forbidden_claims),
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

    return run_real
