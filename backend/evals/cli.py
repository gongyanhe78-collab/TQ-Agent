"""黄金评测命令行入口：加载数据集、引用完整性检查、运行评测、输出报告与门禁。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .db_records import DEFAULT_DATASET, _git_commit, _import_history, _record_to_db
from .loader import (
    check_reference_integrity,
    load_dataset,
    load_manifest,
    verify_manifest,
)
from .real_runner import (
    _ensure_eval_user,
    _load_known_case_codes,
    _load_known_chunk_ids,
    _real_runner_factory,
)
from .reports import write_json, write_markdown
from .runners.harness import GATE_THRESHOLDS, EvaluationHarness, offline_fixture_runner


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
    parser.add_argument("--dataset", type=Path, default=None)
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
    parser.add_argument(
        "--no-record-db", action="store_true", help="评测结束后不写库 eval_runs"
    )
    parser.add_argument(
        "--import-history",
        action="store_true",
        help="导入 docs/evals/trends/*.jsonl 历史趋势到 eval_runs 后退出",
    )
    parser.add_argument(
        "--trend-archive",
        type=Path,
        default=None,
        help="历史趋势文件/目录（默认 docs/evals/trends）",
    )
    args = parser.parse_args()

    if args.import_history:
        return _import_history(args)

    dataset_env = os.getenv("EVAL_DATASET", "").strip()
    dataset = args.dataset or (Path(dataset_env) if dataset_env else DEFAULT_DATASET)
    if not dataset.is_file():
        print(f"数据集不存在：{dataset}")
        return 2
    manifest_path = args.manifest or dataset.with_name(
        dataset.stem + "_manifest.json"
    )

    dataset = load_dataset(dataset)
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

    gate_passed = None
    if args.gate:
        gate_passed = _print_gate(report.summary)

    # 评测落库：写 eval_runs（summary + 完整报告 jsonb）；失败仅告警不阻断退出码。
    record_db = not args.no_record_db and os.getenv(
        "EVAL_RECORD_DB", "true"
    ).lower() not in {"0", "false", "no"}
    if record_db:
        _record_to_db(
            report,
            gate_passed=gate_passed,
            report_json_path=str(args.output_json),
            report_md_path=str(args.output_md),
        )

    if args.gate:
        return 0 if gate_passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
