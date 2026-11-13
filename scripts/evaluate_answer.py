"""回答层 LLM-as-judge 评测：正确性、claim 级引用支撑、忠实度（RAGAS 可选）。

独立于运行期代码的评测脚本：直接调用 Supervisor 全链路（container.supervisor.answer），
只消费返回契约（answer/citations/cases/chunks/images），不修改任何运行期流程。
judge 模型默认 qwen3.7-flash（temperature=0），--ragas 追加 RAGAS faithfulness。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.config import Settings  # noqa: E402
from app.services.container import build_container  # noqa: E402

from answer_eval.judges import (  # noqa: E402
    available_citation_ids,
    build_evidence_map,
    evidence_texts,
    judge_correctness,
    judge_support,
    split_claims,
)


def _is_refused(answer: str) -> bool:
    """判断回答是否为拒答（无法回答/未检索到证据），拒答整段作为单 claim 处理。"""
    return any(
        keyword in answer
        for keyword in ("无法回答", "未提供", "没有检索到", "没有足够证据", "不足以回答")
    )


def evaluate_one(container: Any, item: dict[str, Any], top_k: int) -> dict[str, Any]:
    """跑单个问题：Supervisor 全链路 + claim 拆解 + 支撑判断 + 正确性。

    参数说明：
        container: 运行期服务容器。
        item: 黄金集单条样本。
        top_k: 检索候选数。
    返回：
        包含回答、claim 判定、正确性与证据引用的结果字典。
    """
    question = item["question"]
    response = container.supervisor.answer(question, top_k=top_k)
    answer = str(response.get("answer") or "")
    evidence_map = build_evidence_map(response)
    available_ids = available_citation_ids(response)
    if not answer:
        claims = []
        verdicts = []
    elif _is_refused(answer):
        # 拒答：整段作为 1 条无引用 claim，避免解释性句子被逐条计分稀释指标。
        claims = [{"id": 1, "text": answer, "cited_ids": [], "refused": True}]
        verdicts = [{
            "id": 1,
            "text": answer,
            "cited_ids": [],
            "supported": False,
            "integrity_ok": True,
            "reason": "拒答，无引用证据",
        }]
    else:
        claims = split_claims(container.chat, answer)
        verdicts = judge_support(container.chat, claims, evidence_map) if claims else []
    for verdict in verdicts:
        verdict["integrity_ok"] = all(
            cid in available_ids for cid in verdict["cited_ids"]
        )
    correctness = (
        judge_correctness(container.chat, question, answer, item.get("ground_truth", ""))
        if item.get("ground_truth")
        else {"correct": None, "reason": "无黄金答案，跳过"}
    )
    return {
        "id": item["id"],
        "question": question,
        "question_type": item.get("question_type", ""),
        "source_pdf": item.get("source_pdf", ""),
        "case_code": item.get("case_code", ""),
        "route": response.get("route", ""),
        "answer": answer,
        "claims": verdicts,
        "available_citation_ids": sorted(available_ids),
        "correctness": correctness,
        "ground_truth": item.get("ground_truth", ""),
        "evidence_texts": evidence_texts(response),
    }


def _rate(hits: int, total: int) -> float:
    """除法安全取整到 4 位小数。"""
    return round(hits / max(1, total), 4)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """聚合回答层指标：正确率、claim 支撑率、引用支撑率、引用真实率。"""
    graded = [r for r in results if r["correctness"].get("correct") is not None]
    all_claims = [c for r in results for c in r["claims"]]
    cited_claims = [c for c in all_claims if c["cited_ids"]]
    return {
        "sample_size": len(results),
        "answer_correctness": _rate(
            sum(1 for r in graded if r["correctness"]["correct"]), len(graded)
        ),
        "correctness_graded": len(graded),
        "claim_support_rate": _rate(
            sum(1 for c in all_claims if c["supported"]), len(all_claims)
        ),
        "citation_grounding_rate": _rate(
            sum(1 for c in cited_claims if c["supported"]), len(cited_claims)
        ),
        "citation_integrity_rate": _rate(
            sum(1 for c in cited_claims if c["integrity_ok"]), len(cited_claims)
        ),
        "claim_count": len(all_claims),
        "cited_claim_count": len(cited_claims),
        "by_question_type": _group_summary(results),
    }


def _group_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """按 question_type 汇总正确率与支撑率。"""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        groups.setdefault(r["question_type"], []).append(r)
    out: dict[str, Any] = {}
    for key, items in sorted(groups.items()):
        graded = [r for r in items if r["correctness"].get("correct") is not None]
        claims = [c for r in items for c in r["claims"]]
        cited = [c for c in claims if c["cited_ids"]]
        out[key] = {
            "count": len(items),
            "answer_correctness": _rate(
                sum(1 for r in graded if r["correctness"]["correct"]), len(graded)
            ),
            "claim_support_rate": _rate(
                sum(1 for c in claims if c["supported"]), len(claims)
            ),
            "citation_grounding_rate": _rate(
                sum(1 for c in cited if c["supported"]), len(cited)
            ),
        }
    return out


def run_ragas_faithfulness(results: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """用 RAGAS 0.2.15 计算 faithfulness（纯 LLM judge，无需 embedding）。"""
    try:
        from langchain_openai import ChatOpenAI
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.metrics import faithfulness
    except ImportError as exc:
        return {"status": "skipped", "reason": f"缺少评测依赖：{type(exc).__name__}"}
    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["evidence_texts"],
        }
        for r in results
    ])
    judge = ChatOpenAI(
        api_key=settings.dashscope_api_key,
        base_url=settings.dashscope_base_url,
        model=settings.dashscope_chat_model,
        temperature=0,
    )
    try:
        result = evaluate(
            dataset=dataset,
            metrics=[faithfulness],
            llm=judge,
            run_config=RunConfig(timeout=180, max_retries=3, max_workers=24),
        )
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    scores = result.scores
    return {
        "status": "completed",
        "sample_size": len(scores),
        "faithfulness": round(
            sum(float(s.get("faithfulness", 0.0)) for s in scores) / max(1, len(scores)), 4
        ),
        "details": scores,
    }


def sample_items(items: list[dict[str, Any]], limit: int, by_type: bool) -> list[dict[str, Any]]:
    """抽取子集：--sample by_type 时按 question_type 分层抽样。"""
    if limit <= 0 or limit >= len(items):
        return items
    if not by_type:
        return items[:limit]
    per_type: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        per_type.setdefault(item.get("question_type", ""), []).append(item)
    picked: list[dict[str, Any]] = []
    quota = max(1, limit // max(1, len(per_type)))
    for key in sorted(per_type):
        picked.extend(per_type[key][:quota])
        if len(picked) >= limit:
            break
    return picked[:limit]


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="回答层 LLM-as-judge 评测")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "backend" / "evals" / "retrieval_golden_100.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / ".tmp" / "answer-evaluation.json",
    )
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 题；0 表示全量")
    parser.add_argument("--sample", choices=["none", "by_type"], default="none")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--ragas", action="store_true", help="追加 RAGAS faithfulness")
    parser.add_argument("--ragas-only", action="store_true", help="复用已有报告，只补跑 RAGAS faithfulness")
    args = parser.parse_args()

    settings = Settings.from_env()
    if args.ragas_only:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        report["ragas_faithfulness"] = run_ragas_faithfulness(report["results"], settings)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report["ragas_faithfulness"], ensure_ascii=False, indent=2))
        print(f"output={args.output}")
        return 0
    container = build_container(settings)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    questions = dataset["questions"]
    picked = sample_items(questions, args.limit, args.sample == "by_type")
    results = [evaluate_one(container, item, args.top_k) for item in picked]
    summary = summarize(results)
    report = {
        "dataset_version": dataset.get("dataset_version"),
        "judge_model": settings.dashscope_chat_model,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "summary": summary,
        "failures": [r for r in results if not r["correctness"].get("correct")],
        "results": results,
    }
    if args.ragas:
        report["ragas_faithfulness"] = run_ragas_faithfulness(results, settings)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.ragas:
        print(json.dumps(report["ragas_faithfulness"], ensure_ascii=False, indent=2))
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
