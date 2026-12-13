"""重建黄金集 expected_chunk_ids：按 case_code + required_facts 内容匹配当前 PG text_chunk。

用法：python scripts/refresh_golden_chunk_ids.py [--apply] [--dataset DEV-DOC/eval_data/golden_v1.json]
不加 --apply 时只打印映射建议；加 --apply 才写回数据集与 manifest。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from sqlalchemy import text  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.db.base import create_db_engine  # noqa: E402

TYPE_PRIORITY = ["weather_facts", "circulation", "summary", "forecast", "warning"]

# 人工复核修正：数字类事实易命中个例“过程特征”intro 块，这里锁定含精确答案的详情块。
OVERRIDES = {
    "golden-v1-ret-012": ["276737de-e8a8-4024-8129-d8b3ac88e69b"],
    "golden-v1-rag-010": ["276737de-e8a8-4024-8129-d8b3ac88e69b"],
    "golden-v1-rag-009": ["a711c306-0a34-4d94-9bff-39e18b1627d1"],
}

KEYWORD_TYPE = [
    ("环流", "circulation"),
    ("概况", "summary"),
    ("实况", "weather_facts"),
    ("影响", "weather_facts"),
    ("出现在哪里", "weather_facts"),
    ("最大", "weather_facts"),
    ("最低", "weather_facts"),
    ("多少", "weather_facts"),
    ("超过", "weather_facts"),
    ("雨强", "weather_facts"),
    ("风速", "weather_facts"),
    ("降温", "weather_facts"),
    ("天气现象", "weather_facts"),
    ("强对流", "weather_facts"),
    ("预报", "forecast"),
    ("预警", "warning"),
]


def norm(s: str) -> str:
    """去掉空白用于内容匹配。"""
    return re.sub(r"\s+", "", str(s))


def score_chunk(chunk: dict, facts: list[str], question: str) -> int:
    """综合事实命中与问题关键词打分。"""
    content = norm(chunk["content"])
    score = 2 * sum(1 for f in facts if f and norm(f) in content)
    for kw, ctype in KEYWORD_TYPE:
        if kw in question and chunk["chunk_type"] == ctype:
            score += 1
    return score


def fallback_type(question: str) -> str | None:
    """空 facts 时按问题意图选兜底块类型。"""
    if "环流" in question:
        return "circulation"
    if "概况" in question or "过程是怎样的" in question:
        return "summary"
    if "天气" in question or "现象" in question or "影响" in question:
        return "weather_facts"
    return None


def load_chunks(engine) -> dict[str, list[dict]]:
    """按 case_code 聚合当前 text_chunk。"""
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT c.case_code, tc.chunk_id::text, tc.chunk_type, tc.title, tc.seq, tc.content
            FROM text_chunk tc JOIN case_record c USING (case_id)
            ORDER BY c.case_code, tc.seq
        """)).fetchall()
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r[0], []).append(
            {"chunk_id": r[1], "chunk_type": r[2], "title": r[3], "seq": r[4], "content": r[5]}
        )
    return out


def pick_best(cands: list[dict], facts: list[str], question: str) -> dict:
    """打分并选择最匹配的 chunk；按类型优先级破平。"""
    fb = fallback_type(question)
    if fb:
        fb_cands = [c for c in cands if c["chunk_type"] == fb]
        if fb_cands:
            cands = fb_cands
    scored = sorted(
        cands,
        key=lambda c: (
            -score_chunk(c, facts, question),
            TYPE_PRIORITY.index(c["chunk_type"]) if c["chunk_type"] in TYPE_PRIORITY else 99,
            c["seq"],
        ),
    )
    return scored[0]


def dataset_sha256(payload: dict) -> str:
    """用与评测一致的 GoldenDataset 模型计算规范化哈希（字段补齐默认值 + sort_keys）。"""
    from evals.schemas.dataset import GoldenDataset

    return GoldenDataset.model_validate(payload).dataset_sha256()


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="重建黄金集 expected_chunk_ids")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "DEV-DOC/eval_data/golden_v1.json")
    parser.add_argument("--apply", action="store_true", help="写回数据集与 manifest")
    args = parser.parse_args()

    ds = json.loads(args.dataset.read_text(encoding="utf-8"))
    engine = create_db_engine(Settings.from_env())
    chunks_by_code = load_chunks(engine)

    mapping: dict[str, list[str]] = {}
    problems: list[str] = []
    for case in ds["cases"]:
        if not case.get("expected_chunk_ids"):
            continue
        facts = [f for f in (case.get("required_facts") or []) if f]
        cands = []
        for code in case.get("expected_case_codes") or []:
            cands.extend(chunks_by_code.get(code, []))
        if not cands:
            problems.append(f"{case['case_id']}: case_code 无 chunk")
            continue
        override = OVERRIDES.get(case["case_id"])
        if override:
            best = {"chunk_id": override[0], "chunk_type": "override", "title": "人工覆盖", "seq": 0, "content": ""}
        else:
            best = pick_best(cands, facts, case["question"])
        mapping[case["case_id"]] = [best["chunk_id"]]
        score = score_chunk(best, facts, case["question"])
        fact_hit = " + ".join(f for f in facts if norm(f) in norm(best["content"])) or "(无)"
        code0 = (case.get("expected_case_codes") or ["?"])[0]
        print(f"{case['case_id']} | {code0} | score={score} | fact_hit={fact_hit} | "
              f"{best['chunk_id'][:8]} | {best['chunk_type']} | {best['title']}")

    if problems:
        for p in problems:
            print("问题:", p)
        return 2

    if not args.apply:
        print("dry-run 完成，共映射", len(mapping), "条；加 --apply 写回。")
        return 0

    updated = 0
    for case in ds["cases"]:
        if case.get("case_id") in mapping:
            case["expected_chunk_ids"] = mapping[case["case_id"]]
            updated += 1
    ds.pop("dataset_sha256", None)  # 数据集文件不存哈希，哈希只进 manifest
    ds_sha = dataset_sha256(ds)
    args.dataset.write_text(json.dumps(ds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_path = args.dataset.with_name(args.dataset.stem + "_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_sha256"] = ds_sha
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写回：更新 {updated} 条，manifest sha256={ds_sha[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



