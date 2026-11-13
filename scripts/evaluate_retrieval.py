"""评测 Milvus 混合召回与 qwen3-rerank 的 chunk 命中效果。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.services.model_client.embedding import DashScopeEmbeddingClient  # noqa: E402
from app.services.model_client.rerank import DashScopeRerankClient  # noqa: E402
from app.services.query.models import ChunkEvidence  # noqa: E402
from app.services.vector.hybrid import MilvusHybridRetriever  # noqa: E402
from app.storage.milvus.client import build_milvus_client  # noqa: E402


class CachedEmbeddingClient:
    """缓存同一问题向量，避免 baseline 与 rerank 重复请求嵌入模型。"""

    def __init__(self, client: DashScopeEmbeddingClient):
        self.client = client
        self.cache: dict[str, list[float]] = {}

    def embed_query(self, question: str) -> list[float]:
        """返回问题向量，相同问题只调用一次远端模型。"""
        if question not in self.cache:
            self.cache[question] = self.client.embed_query(question)
        return self.cache[question]


def first_relevant_rank(chunk_ids: list[str], expected_ids: set[str]) -> int | None:
    """返回第一个目标 chunk 的一基序号，未命中返回 None。"""
    for index, chunk_id in enumerate(chunk_ids, 1):
        if chunk_id in expected_ids:
            return index
    return None


def summarize_ranks(ranks: list[int | None]) -> dict[str, float]:
    """聚合 Hit@k、Recall@k 与 MRR@5；单目标黄金集 Recall 等于 Hit。"""
    total = max(1, len(ranks))

    def hit_at(k: int) -> float:
        return round(sum(rank is not None and rank <= k for rank in ranks) / total, 4)

    reciprocal = sum(1.0 / rank for rank in ranks if rank is not None and rank <= 5)
    return {
        "hit_at_1": hit_at(1),
        "hit_at_3": hit_at(3),
        "hit_at_5": hit_at(5),
        "recall_at_5": hit_at(5),
        "mrr_at_5": round(reciprocal / total, 4),
    }


def context_text(hit: ChunkEvidence) -> str:
    """输出给 RAGAS 的证据文本，保留标题和正文层级。"""
    return f"{hit.title}\n{hit.text}"


def evaluate_one(
    item: dict[str, Any],
    candidates: list[ChunkEvidence],
    reranked: list[ChunkEvidence],
) -> dict[str, Any]:
    """计算单个问题在 RRF 前30、baseline 前5 与 rerank 前5 的排名。"""
    expected = set(item["expected_chunk_ids"])
    candidate_ids = [hit.chunk_id for hit in candidates]
    baseline_ids = candidate_ids[:5]
    rerank_ids = [hit.chunk_id for hit in reranked]
    return {
        "id": item["id"],
        "question": item["question"],
        "question_type": item["question_type"],
        "source_pdf": item["source_pdf"],
        "case_code": item["case_code"],
        "expected_chunk_ids": list(expected),
        "candidate_rank": first_relevant_rank(candidate_ids, expected),
        "baseline_rank": first_relevant_rank(baseline_ids, expected),
        "rerank_rank": first_relevant_rank(rerank_ids, expected),
        "baseline_chunk_ids": baseline_ids,
        "rerank_chunk_ids": rerank_ids,
        "rerank_contexts": [context_text(hit) for hit in reranked],
        "reference_context": item["reference_context"],
        "ground_truth": item["ground_truth"],
    }


def group_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """按文本块类型或源 PDF 汇总两组命中指标。"""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[field]), []).append(row)
    return {
        key: {
            "count": len(items),
            "candidate_recall_at_30": round(
                sum(item["candidate_rank"] is not None for item in items)
                / max(1, len(items)),
                4,
            ),
            "baseline": summarize_ranks([item["baseline_rank"] for item in items]),
            "rerank": summarize_ranks([item["rerank_rank"] for item in items]),
        }
        for key, items in sorted(groups.items())
    }


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """生成总体、分组和变化统计。"""
    baseline = summarize_ranks([item["baseline_rank"] for item in rows])
    rerank = summarize_ranks([item["rerank_rank"] for item in rows])
    return {
        "sample_size": len(rows),
        "candidate_recall_at_30": round(
            sum(item["candidate_rank"] is not None for item in rows) / max(1, len(rows)), 4
        ),
        "baseline": baseline,
        "rerank": rerank,
        "delta_hit_at_5": round(rerank["hit_at_5"] - baseline["hit_at_5"], 4),
        "improved": sum(
            item["rerank_rank"] is not None
            and (item["baseline_rank"] is None or item["rerank_rank"] < item["baseline_rank"])
            for item in rows
        ),
        "regressed": sum(
            item["baseline_rank"] is not None
            and (item["rerank_rank"] is None or item["rerank_rank"] > item["baseline_rank"])
            for item in rows
        ),
        "by_chunk_type": group_summary(rows, "question_type"),
        "by_source_pdf": group_summary(rows, "source_pdf"),
    }


def run_ragas(rows: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """用 RAGAS 计算上下文精确率/召回率；缺依赖时明确跳过。"""
    try:
        from langchain_openai import ChatOpenAI
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.metrics import context_precision, context_recall
    except ImportError as exc:
        return {"status": "skipped", "reason": f"缺少评测依赖：{type(exc).__name__}"}
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": row["question"],
                "retrieved_contexts": row["rerank_contexts"],
                "reference": row["ground_truth"],
            }
            for row in rows
        ]
    )
    judge = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        model=settings.dashscope_chat_model,
        temperature=0,
    )
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[context_precision, context_recall],
            llm=judge,
            run_config=RunConfig(timeout=180, max_retries=3, max_workers=24),
        )
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    scores = result.scores
    averages = {
        metric: round(
            sum(float(item.get(metric, 0.0)) for item in scores) / max(1, len(scores)),
            4,
        )
        for metric in ("context_precision", "context_recall")
    }
    return {
        "status": "completed",
        "sample_size": len(scores),
        "metrics": averages,
        "details": scores,
    }


def main() -> int:
    """命令行入口：先本地严格指标，再可选执行 RAGAS。"""
    parser = argparse.ArgumentParser(description="运行 100 题混合检索与 rerank 评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "backend" / "evals" / "retrieval_golden_100.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / ".tmp" / "retrieval-evaluation.json",
    )
    parser.add_argument("--ragas", action="store_true", help="额外运行 RAGAS 上下文指标")
    parser.add_argument("--ragas-only", action="store_true", help="复用已有报告，只补跑 RAGAS")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.ragas_only:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        report["ragas"] = run_ragas(report["results"], settings)
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(report["ragas"], ensure_ascii=False, indent=2))
        print(f"output={args.output}")
        return 0
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    embedding = CachedEmbeddingClient(DashScopeEmbeddingClient(settings))
    reranker = DashScopeRerankClient(settings)
    if not reranker.is_available():
        raise RuntimeError("rerank 配置不可用，无法执行对照评测")
    milvus = build_milvus_client(settings)
    rows: list[dict[str, Any]] = []
    try:
        vector = MilvusHybridRetriever(settings, client=milvus)
        for item in dataset["questions"]:
            question = item["question"]
            candidates = vector.search_chunks(
                question,
                embedding.embed_query(question),
                top_k=settings.rerank_candidate_top_k,
            )
            reranked = reranker.rerank(question, candidates, top_n=5)
            rows.append(evaluate_one(item, candidates, reranked))
    finally:
        milvus.close()
    report = {
        "dataset_version": dataset["dataset_version"],
        "knowledge_version": dataset["knowledge_version"],
        "rerank_model": settings.dashscope_rerank_model,
        "candidate_top_k": settings.rerank_candidate_top_k,
        "summary": build_summary(rows),
        "failures": [item for item in rows if item["rerank_rank"] is None],
        "results": rows,
    }
    if args.ragas:
        report["ragas"] = run_ragas(rows, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    if args.ragas:
        print(json.dumps(report["ragas"], ensure_ascii=False, indent=2))
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
