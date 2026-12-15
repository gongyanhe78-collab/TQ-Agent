"""评测 Harness：离线固定夹具 / 真实模型双执行器、并发执行与汇总报告。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import threading
from datetime import datetime, timezone
from typing import Any

from ..metrics.answer import (
    abstention_accuracy,
    citation_support_rate,
    forbidden_claim_count,
    required_fact_coverage,
)
from ..metrics.retrieval import (
    case_hit_rate,
    chunk_hit_rate,
    evidence_id_hit_rate,
    hit_at_k,
    mrr,
    no_result_accuracy,
    recall_at_k,
    route_accuracy,
)
from ..schemas.dataset import (
    EvaluationCaseResult,
    EvaluationReport,
    GoldenCase,
    GoldenDataset,
)

# 门禁指标及其默认阈值（对应旧分支真实模型门禁）。
GATE_THRESHOLDS: dict[str, float] = {
    "route_accuracy": 0.70,
    "case_hit_rate": 0.80,
    "evidence_id_hit_rate": 0.85,
    "required_fact_coverage": 0.65,
    "citation_support_rate": 1.0,
    "abstention_accuracy": 0.95,
}

# 汇总指标计算函数（按顺序输出，缺失的指标自动跳过）。
_SUMMARY_METRICS: dict[str, Callable[[list[EvaluationCaseResult]], float]] = {
    "route_accuracy": route_accuracy,
    "case_hit_rate": case_hit_rate,
    "chunk_hit_rate": chunk_hit_rate,
    "hit_at_3": lambda results: hit_at_k(results, 3),
    "recall_at_5": lambda results: recall_at_k(results, 5),
    "mrr": mrr,
    "evidence_id_hit_rate": evidence_id_hit_rate,
    "no_result_accuracy": no_result_accuracy,
    "required_fact_coverage": required_fact_coverage,
    "citation_support_rate": citation_support_rate,
    "abstention_accuracy": abstention_accuracy,
}


def offline_fixture_runner(case: GoldenCase, seed: int = 0) -> EvaluationCaseResult:
    """离线固定夹具：不调用真实模型，只输出空证据与拒答。

    参数说明：
        case: 黄金样例。
        seed: 预留的确定性种子（当前夹具不使用）。
    返回：
        标记 offline_fixture=True 的拒答结果。
    """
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
        actual_route="clarify",
        no_result=True,
        abstained=True,
        offline_fixture=True,
    )


def _snapshot_result(case: GoldenCase, result: dict[str, Any]) -> EvaluationCaseResult:
    """把真实模型返回字典快照为 EvaluationCaseResult（含期望值）。"""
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
        actual_route=str(result.get("route") or ""),
        actual_case_codes=[
            str(item.get("case_code") or item.get("case_id") or "")
            for item in result.get("cases") or []
        ],
        actual_chunk_ids=[
            str(item.get("chunk_id") or "") for item in result.get("chunks") or []
        ],
        answer=str(result.get("answer") or ""),
        contexts=[
            "\n".join(
                str(part or "").strip()
                for part in (
                    item.get("title"),
                    item.get("text"),
                )
                if str(part or "").strip()
            )
            for item in result.get("chunks") or []
        ],
        cited_evidence_ids=[
            str(item.get("citation_id") or "") for item in result.get("citations") or []
        ],
        no_result=not (result.get("cases") or result.get("chunks")),
        abstained=not str(result.get("answer") or "").strip(),
        latency_ms=int(result.get("latency_ms") or 0),
    )


def _summarize(results: list[EvaluationCaseResult]) -> dict[str, float]:
    """按 GATE_THRESHOLDS 与 _SUMMARY_METRICS 计算汇总指标。"""
    summary: dict[str, float] = {}
    for key, fn in _SUMMARY_METRICS.items():
        summary[key] = fn(results)
    summary["forbidden_claim_count"] = float(forbidden_claim_count(results))
    # 当前 Supervisor 运行期响应可能不返回 chunks；该值用于门禁判断是否有
    # 实际证据 ID 可供 evidence_id_hit_rate 评估，避免把“无观测数据”误判为 0 分。
    summary["evidence_id_scoped_count"] = float(
        sum(1 for item in results if item.actual_chunk_ids)
    )
    return summary


class EvaluationHarness:
    """接收可注入的样例执行器，输出确定性汇总报告。

    参数说明：
        case_runner: callable(case, seed) -> EvaluationCaseResult | dict，
            真实模式由调用方注入（内部调用 Supervisor.answer）。
        git_commit: 运行版本标识，写入报告。
        real_model: 是否真实模型运行（离线夹具为 False）。
    """

    def __init__(
        self,
        case_runner: Callable[[GoldenCase, int], EvaluationCaseResult | dict[str, Any]],
        *,
        git_commit: str = "unknown",
        real_model: bool = False,
        case_timeout_seconds: float = 300.0,
    ) -> None:
        """初始化评测执行器。

        参数说明：
            case_runner: 单例执行器（真实模式内部调用 Supervisor.answer）。
            git_commit: 运行版本标识。
            real_model: 是否真实模型运行。
            case_timeout_seconds: 单例墙钟超时（秒），防止个别模型调用挂起拖垮整轮评测。
        """
        self.case_runner = case_runner
        self.git_commit = git_commit
        self.real_model = real_model
        self.case_timeout_seconds = case_timeout_seconds

    def _run_one(
        self,
        case: GoldenCase,
        seed: int,
    ) -> EvaluationCaseResult:
        """执行单个样例并把结果规范化为 EvaluationCaseResult。

        参数说明：
            case: 黄金样例。
            seed: 确定性种子。
        返回：
            规范化后的单例结果（真实模型返回字典时做快照转换）。
        """
        raw = self._run_with_timeout(case, seed)
        if isinstance(raw, EvaluationCaseResult):
            return raw
        return _snapshot_result(case, dict(raw))

    def _run_with_timeout(self, case: GoldenCase, seed: int) -> EvaluationCaseResult | dict[str, Any]:
        """带单例墙钟超时执行样例；超时后返回 timeout 标记结果，不阻塞整轮评测。

        参数说明：
            case: 黄金样例。
            seed: 确定性种子。
        返回：
            执行结果（dict）或超时标记结果；执行器异常原样抛出。
        """
        timeout = self.case_timeout_seconds
        if timeout <= 0:
            return self.case_runner(case, seed)
        holder: dict[str, Any] = {}

        def _run() -> None:
            """在 daemon 线程内执行样例执行器，超时不阻塞进程退出。"""
            try:
                holder["raw"] = self.case_runner(case, seed)
            except Exception as exc:  # noqa: BLE001 - 异常在 join 后统一抛出
                holder["error"] = exc

        worker = threading.Thread(target=_run, name="eval-case-timeout", daemon=True)
        worker.start()
        worker.join(timeout=timeout)
        if worker.is_alive():
            return {"error": "timeout", "latency_ms": int(timeout * 1000)}
        if "error" in holder:
            raise holder["error"]
        return holder["raw"]

    def run(
        self,
        dataset: GoldenDataset,
        *,
        max_concurrency: int = 4,
        seed: int = 0,
        case_id: str | None = None,
        category: str | None = None,
    ) -> EvaluationReport:
        """执行筛选后的样例并聚合为单个报告对象。

        参数说明：
            dataset: 已通过引用完整性检查的数据集。
            max_concurrency: 并发上限（默认 4）。
            seed: 确定性种子，透传给夹具。
            case_id: 只运行指定样例。
            category: 只运行指定类别。
        返回：
            EvaluationReport（summary/results/failures 一次生成）。
        """
        cases = dataset.cases
        if case_id is not None:
            cases = [item for item in cases if item.case_id == case_id]
        if category is not None:
            cases = [item for item in cases if item.category == category]
        if not cases:
            raise ValueError("筛选后没有可运行的样例")

        started_at = datetime.now(timezone.utc).isoformat()
        results: list[EvaluationCaseResult] = []
        with ThreadPoolExecutor(max_workers=max(1, max_concurrency)) as executor:
            # 用 future -> case 映射保证结果顺序与数据集一致，避免索引错位。
            futures = [executor.submit(self._run_one, case, seed) for case in cases]
            for future in futures:
                results.append(future.result())
        ended_at = datetime.now(timezone.utc).isoformat()

        return EvaluationReport(
            git_commit=self.git_commit,
            dataset_sha256=dataset.dataset_sha256(),
            dataset_version=dataset.dataset_version,
            started_at=started_at,
            ended_at=ended_at,
            real_model=self.real_model,
            summary=_summarize(results),
            results=results,
        )


