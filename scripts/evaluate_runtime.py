"""运行期真实模型冒烟评测。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.services.container import build_container  # noqa: E402


def load_dataset(path: Path) -> dict[str, Any]:
    """读取 UTF-8 评测集。"""
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_case(container: Any, case: dict[str, Any], real_model: bool) -> dict[str, Any]:
    """执行单个问题并计算路由、命中、事实和引用指标。"""
    started = time.perf_counter()
    if real_model:
        response = container.qa.answer(case["question"], top_k=int(case.get("top_k", 10)))
        route = str(response["route"])
        case_codes = [item["case_code"] for item in response["cases"]]
        chunk_types = [item["chunk_type"] for item in response["chunks"]]
        answer = str(response["answer"])
        llm_status = str(response["llm_status"])
        citations = response["citations"]
    else:
        result = container.retrieval.retrieve(
            case["question"],
            top_k=int(case.get("top_k", 10)),
        )
        route = result.route
        case_codes = [item.case_code for item in result.cases]
        chunk_types = [item.chunk_type for item in result.chunks]
        answer = ""
        llm_status = "not_called"
        citations = []

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    expected_codes = case.get("expected_case_codes") or []
    expected_chunk_types = case.get("expected_chunk_types") or []
    required_facts = case.get("required_facts") or []
    matched_facts = [
        fact for fact in required_facts if fact.casefold() in answer.casefold()
    ]
    cited_ids = set(re.findall(r"[\[【]([RPC]\d+)[\]】]", answer))
    citation_present = bool(cited_ids)
    citation_supported = _citation_supported(answer, citations)
    return {
        "id": case["id"],
        "category": case.get("category", ""),
        "question": case["question"],
        "expected_route": case.get("expected_route"),
        "actual_route": route,
        "route_hit": route == case.get("expected_route"),
        "expected_case_codes": expected_codes,
        "returned_case_codes": case_codes,
        "case_hit": _any_hit(expected_codes, case_codes),
        "expected_chunk_types": expected_chunk_types,
        "returned_chunk_types": chunk_types,
        "chunk_hit": _any_hit(expected_chunk_types, chunk_types),
        "required_facts": required_facts,
        "matched_facts": matched_facts,
        "fact_coverage": len(matched_facts) / len(required_facts) if required_facts else 1.0,
        "citation_present": citation_present,
        "citation_supported": citation_supported,
        "citation_count": len(citations),
        "llm_status": llm_status,
        "latency_ms": latency_ms,
        "answer": answer,
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    """聚合评测指标。"""
    total = max(1, len(results))

    def average(field: str) -> float:
        return round(sum(float(item[field]) for item in results) / total, 4)

    return {
        "route_accuracy": average("route_hit"),
        "case_hit_rate": average("case_hit"),
        "chunk_hit_rate": average("chunk_hit"),
        "required_fact_coverage": average("fact_coverage"),
        "citation_support_rate": round(
            sum(1 for item in results if item["citation_supported"]) / total,
            4,
        ),
    }


def _any_hit(expected: list[str], actual: list[str]) -> bool:
    """判断期望集合与返回集合是否至少有一个交集。"""
    if not expected:
        return True
    return bool(set(expected) & set(actual))


def _citation_supported(answer: str, citations: list[dict[str, Any]]) -> bool:
    """回答中的引用编号必须全部来自本次返回的证据列表。"""
    cited_ids = set(re.findall(r"[\[【]([RPC]\d+)[\]】]", answer))
    available_ids = {
        str(item.get("citation_id") or "")
        for item in citations
        if item.get("citation_id")
    }
    return bool(cited_ids and cited_ids <= available_ids)


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="运行重建版运行期冒烟评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "backend" / "evals" / "runtime_smoke.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / ".tmp" / "runtime-eval.json",
    )
    parser.add_argument("--retrieval-only", action="store_true", help="只评测检索，不调用聊天模型")
    parser.add_argument("--enforce", action="store_true", help="指标低于门禁时返回非零退出码")
    args = parser.parse_args()

    container = build_container(Settings.from_env())
    dataset = load_dataset(args.dataset)
    results = [
        evaluate_case(container, case, real_model=not args.retrieval_only)
        for case in dataset["cases"]
    ]
    summary = summarize(results)
    report = {
        "dataset_version": dataset.get("dataset_version"),
        "knowledge_version": dataset.get("knowledge_version"),
        "real_model": not args.retrieval_only,
        "summary": summary,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    print(f"report={args.output}")

    if args.enforce:
        gate_ok = (
            summary["route_accuracy"] >= 0.8
            and summary["case_hit_rate"] >= 0.8
            and summary["required_fact_coverage"] >= 0.8
            and summary["citation_support_rate"] >= 0.8
        )
        return 0 if gate_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
