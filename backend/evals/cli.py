"""黄金评测命令行入口：加载数据集、引用完整性检查、运行评测、输出报告与门禁。"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from .loader import (
    check_reference_integrity,
    load_dataset,
    load_manifest,
    verify_manifest,
)
from .reports import write_json, write_markdown
from .runners.harness import GATE_THRESHOLDS, EvaluationHarness, offline_fixture_runner
from .schemas.dataset import EvaluationCaseResult, GoldenCase

# 默认路径：仓库根 DEV-DOC/eval_data/golden_v1.json
DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2]
    / "DEV-DOC"
    / "eval_data"
    / "golden_v1.json"
)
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


def _print_gate(summary: dict[str, float]) -> bool:
    """打印门禁对照表并返回是否全部达标。"""
    ok = True
    print("门禁对照：")
    for metric, threshold in GATE_THRESHOLDS.items():
        actual = summary.get(metric)
        if actual is None:
            continue
        if (
            metric == "evidence_id_hit_rate"
            and summary.get("evidence_id_scoped_count", 0.0) <= 0
        ):
            print("  [跳过] evidence_id_hit_rate：运行期响应未暴露 chunk_id")
            continue
        passed = actual >= threshold
        ok = ok and passed
        # Windows GBK 控制台无法输出 emoji，使用中文标记。
        print(f"  {'[通过]' if passed else '[未达标]'} {metric}: {actual} >= {threshold}")
    return ok


def main() -> int:
    """命令行入口：解析参数并执行评测。"""
    parser = argparse.ArgumentParser(description="黄金评测 Harness")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--offline", action="store_true", help="使用离线固定夹具，不调用真实模型")
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--max-concurrency", type=int, default=4)
    parser.add_argument("--output-json", type=Path, default=Path(".tmp/eval-report.json"))
    parser.add_argument("--output-md", type=Path, default=Path(".tmp/eval-report.md"))
    parser.add_argument("--gate", action="store_true", help="运行后执行门禁检查，不达标返回非零")
    parser.add_argument("--skip-integrity", action="store_true", help="跳过引用完整性检查")
    parser.add_argument("--no-ragas", action="store_true", help="跳过 Ragas 客观回答指标（默认开启）")
    args = parser.parse_args()

    if not args.dataset.is_file():
        print(f"数据集不存在：{args.dataset}")
        return 2
    manifest_path = args.manifest or args.dataset.with_name(
        args.dataset.stem + "_manifest.json"
    )

    dataset = load_dataset(args.dataset)
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        problems = verify_manifest(dataset, manifest)
        if problems:
            print("数据集清单校验失败：")
            for problem in problems:
                print(f"  - {problem}")
            return 2
    else:
        print(f"警告：清单不存在 {manifest_path}，跳过哈希校验。")

    if not args.skip_integrity:
        known_codes = _load_known_case_codes()
        known_chunks = _load_known_chunk_ids()
        problems = check_reference_integrity(
            dataset,
            known_case_codes=known_codes,
            known_chunk_ids=known_chunks,
        )
        if problems:
            print("引用完整性检查失败：")
            for problem in problems[:20]:
                print(f"  - {problem}")
            if len(problems) > 20:
                print(f"  ... 共 {len(problems)} 条")
            return 2

    # 组装执行器：离线夹具或真实模型。
    case_timeout_seconds = float(
        os.getenv("EVAL_CASE_TIMEOUT_SECONDS", "") or 300.0
    )
    if args.offline:
        harness = EvaluationHarness(
            offline_fixture_runner,
            git_commit=_git_commit(),
            real_model=False,
            case_timeout_seconds=case_timeout_seconds,
        )
    else:
        from app.services.container import build_container

        container = build_container()
        eval_user_id = _ensure_eval_user(container)
        harness = EvaluationHarness(
            _real_runner_factory(container, eval_user_id),
            git_commit=_git_commit(),
            real_model=True,
            case_timeout_seconds=case_timeout_seconds,
        )

    report = harness.run(
        dataset,
        max_concurrency=args.max_concurrency,
        case_id=args.case_id,
        category=args.category,
    )
    # 真实模式默认追加 Ragas 客观回答指标（faithfulness / answer_relevancy），
    # 结果写入 summary（ragas_ 前缀），供报告与基线对比展示；--no-ragas 可关闭。
    if report.real_model and not args.no_ragas:
        from app.core.config import Settings
        from .metrics.ragas_metrics import run_ragas_answer_metrics

        ragas_scores = run_ragas_answer_metrics(
            report.results,
            Settings.from_env(),
        )
        if ragas_scores:
            report.summary.update(ragas_scores)
    write_json(report, args.output_json)
    write_markdown(report, args.output_md)
    print(json.dumps(report.summary, ensure_ascii=False, indent=2))
    print(f"report_json={args.output_json}")
    print(f"report_md={args.output_md}")
    print(f"失败样例数：{len(report.failures)}")

    if args.gate:
        return 0 if _print_gate(report.summary) else 1
    return 0


def _git_commit() -> str:
    """读取当前 Git 提交短哈希；失败时返回 unknown。"""
    try:
        import subprocess

        output = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return output.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())


