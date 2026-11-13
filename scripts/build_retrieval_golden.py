"""从 PostgreSQL 真实文本块构建 100 条检索黄金问题。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import psycopg  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.services.model_client.chat import DashScopeChatClient  # noqa: E402


TYPE_QUOTAS = {
    "circulation": 30,
    "forecast": 17,
    "summary": 10,
    "warning": 4,
    "weather_facts": 39,
}


def fetch_chunks(settings: Settings) -> list[dict[str, Any]]:
    """读取由 resource PDF 构建的全部文本块及其个例定位。"""
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            """
            SELECT tc.chunk_id::text, tc.case_id::text, c.case_code, c.title,
                   c.source_pdf, c.source_pages, tc.chunk_type, tc.title,
                   tc.seq, tc.content
            FROM text_chunk tc
            JOIN case_record c USING (case_id)
            ORDER BY c.source_pdf, c.case_code, tc.seq
            """
        ).fetchall()
    keys = (
        "chunk_id", "case_id", "case_code", "case_title", "source_pdf",
        "source_pages", "chunk_type", "title", "seq", "content",
    )
    return [dict(zip(keys, row)) for row in rows]


def choose_evenly(items: list[Any], limit: int) -> list[Any]:
    """按原顺序均匀抽取指定数量，并保留首尾样本。"""
    if limit <= 0 or not items:
        return []
    if limit >= len(items):
        return list(items)
    if limit == 1:
        return [items[0]]
    indices = [round(index * (len(items) - 1) / (limit - 1)) for index in range(limit)]
    return [items[index] for index in indices]


def select_chunks(chunks: list[dict[str, Any]], target: int = 100) -> list[dict[str, Any]]:
    """按文本块类型配额抽样，确保 24 个例和全部灾种内容均被覆盖。"""
    if target != sum(TYPE_QUOTAS.values()):
        raise ValueError(f"当前版本只支持 {sum(TYPE_QUOTAS.values())} 条")
    selected: list[dict[str, Any]] = []
    for chunk_type, quota in TYPE_QUOTAS.items():
        candidates = [item for item in chunks if item["chunk_type"] == chunk_type]
        selected.extend(choose_evenly(candidates, quota))
    if len({item["case_id"] for item in selected}) < len({item["case_id"] for item in chunks}):
        raise ValueError("抽样未覆盖全部个例，请调整类型配额")
    return sorted(selected, key=lambda item: (item["source_pdf"], item["case_code"], item["seq"]))


def fallback_question(chunk: dict[str, Any]) -> str:
    """模型失败时生成带个例定位和原文锚点的可回答问题。"""
    section = str(chunk["title"]).rsplit("->", 1)[-1].strip()
    anchor = re.split(r"[。；！？]", str(chunk["content"]).strip())[0][:28]
    return f"在《{chunk['case_title']}》的“{section}”中，原文“{anchor}”说明了什么？"


def parse_question_json(text: str) -> list[dict[str, Any]]:
    """解析模型返回的 JSON，容忍 Markdown 代码块和前置说明。"""
    cleaned = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.S | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start < 0 or end < start:
        raise ValueError("模型输出中没有 JSON 数组")
    payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, list):
        raise ValueError("模型输出不是 JSON 数组")
    return [item for item in payload if isinstance(item, dict)]


def generate_batch(
    client: DashScopeChatClient | None,
    chunks: list[dict[str, Any]],
) -> dict[int, dict[str, str]]:
    """为一批文本块各生成一个问题，失败项由调用方使用兜底问题。"""
    if client is None:
        return {}
    blocks = []
    for index, chunk in enumerate(chunks, 1):
        blocks.append(
            f"[{index}]\n个例：{chunk['case_title']}\n类型：{chunk['chunk_type']}\n"
            f"标题：{chunk['title']}\n原文：{chunk['content']}"
        )
    system_prompt = (
        "你是气象资料评测集构建器。对每个编号原文恰好生成1个具体、自然、可检索的"
        "中文问题，只能使用该条原文事实。问题应包含个例日期或过程名，不能使用"
        "“本文/该段”等指代；应为解释型或事实描述型，不要只问单个数字，也不要"
        "生成相似个例查询。answer必须从原文摘取可验证短语。只输出合法JSON数组，"
        "每项仅含source_index、question、answer，不要解释。"
    )
    try:
        output = client.answer(
            f"请生成{len(chunks)}条问题，source_index必须覆盖1到{len(chunks)}。",
            system_prompt,
            blocks,
        )
        items = parse_question_json(output)
    except Exception:
        return {}
    parsed: dict[int, dict[str, str]] = {}
    for item in items:
        try:
            source_index = int(item["source_index"])
        except (KeyError, TypeError, ValueError):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if 1 <= source_index <= len(chunks) and question and answer:
            parsed.setdefault(source_index, {"question": question, "answer": answer})
    return parsed


def build_dataset(chunks: list[dict[str, Any]], client: Any | None) -> dict[str, Any]:
    """逐批生成问题，校验唯一性并写入可追溯的黄金字段。"""
    questions: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for offset in range(0, len(chunks), 10):
        batch = chunks[offset : offset + 10]
        generated = generate_batch(client, batch)
        for local_index, chunk in enumerate(batch, 1):
            item = generated.get(local_index) or {}
            question = str(item.get("question") or "").strip()
            answer = str(item.get("answer") or "").strip()
            if not question or question in seen_questions:
                question = fallback_question(chunk)
                answer = str(chunk["content"])[:180]
            seen_questions.add(question)
            verbatim = _normalize_text(answer) in _normalize_text(chunk["content"])
            questions.append(
                {
                    "id": f"ret-{len(questions) + 1:03d}",
                    "question": question,
                    "source_pdf": chunk["source_pdf"],
                    "case_id": chunk["case_id"],
                    "case_code": chunk["case_code"],
                    "case_title": chunk["case_title"],
                    "chunk_id": chunk["chunk_id"],
                    "expected_chunk_ids": [chunk["chunk_id"]],
                    "expected_chunk_types": [chunk["chunk_type"]],
                    "chunk_title": chunk["title"],
                    "chunk_seq": chunk["seq"],
                    "question_type": chunk["chunk_type"],
                    "ground_truth": answer or str(chunk["content"])[:180],
                    "ground_truth_verbatim": verbatim,
                    "reference_context": chunk["content"],
                }
            )
    return {
        "dataset_version": "retrieval-golden-v1",
        "knowledge_version": "risk-rebuild-20261111",
        "generation": {
            "source": "PostgreSQL text_chunk，文本由 resource 下 7 份 PDF 构建",
            "question_model": "qwen3.7-flash",
            "selection": TYPE_QUOTAS,
            "question_count": len(questions),
            "case_count": len({item["case_id"] for item in questions}),
            "source_pdf_count": len({item["source_pdf"] for item in questions}),
            "chunk_type_count": dict(Counter(item["question_type"] for item in questions)),
        },
        "questions": questions,
    }


def _normalize_text(value: str) -> str:
    """去掉空白和常见标点，用于判断答案是否为原文片段。"""
    return re.sub(r"[\s，。；：、,.!?！？（）()《》\-—～~]", "", value)


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="构建 100 条真实资料检索黄金集")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "backend" / "evals" / "retrieval_golden_100.json",
    )
    parser.add_argument("--no-llm", action="store_true", help="只使用可重复的兜底问题")
    args = parser.parse_args()
    settings = Settings.from_env()
    chunks = fetch_chunks(settings)
    selected = select_chunks(chunks, 100)
    client = None if args.no_llm else DashScopeChatClient(settings)
    dataset = build_dataset(selected, client)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dataset["generation"], ensure_ascii=False, indent=2))
    print(f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
