"""全量构建 resource 目录下的所有 PDF。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.pipeline import build_pdf
from app.core.config import Settings


def main() -> int:
    """逐个构建 PDF，并输出汇总结果。"""
    parser = argparse.ArgumentParser(description="全量构建 PDF 到三存储")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="仅使用规则指标，不调用 LLM",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    pdf_paths = sorted(settings.resource_dir.glob("*.pdf"))
    if not pdf_paths:
        raise RuntimeError(f"未找到 PDF：{settings.resource_dir}")

    results: list[dict] = []
    for pdf_path in pdf_paths:
        print(f"[BUILD] {pdf_path.name}", flush=True)
        try:
            result = build_pdf(
                pdf_path,
                settings,
                use_llm_metrics=not args.skip_llm,
            )
            results.append(
                {
                    "pdf": pdf_path.name,
                    "status": result["status"],
                    "cases": result["case_count"],
                    "chunks": result["chunk_count"],
                    "vectors": result["vector_count"],
                    "images": result["image_count"],
                    "image_disasters": result["image_disaster_count"],
                }
            )
            print(
                f"[DONE] {pdf_path.name} cases={result['case_count']} "
                f"chunks={result['chunk_count']} images={result['image_count']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - 汇总每个 PDF 的失败原因
            results.append({"pdf": pdf_path.name, "status": "failed", "error": str(exc)})
            print(f"[FAILED] {pdf_path.name}: {exc}", flush=True)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(item["status"] == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
