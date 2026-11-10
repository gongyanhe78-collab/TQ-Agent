"""按现有数据库个例重建全部 PDF 图片与图片-灾种映射。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.images import build_images_for_pdf
from app.builder.pdf_reader import read_pdf_document
from app.builder.persisted_cases import load_persisted_cases
from app.core.config import Settings


def main() -> int:
    """逐 PDF 重建图片对象和映射，不重跑 LLM/Embedding。"""
    settings = Settings.from_env()
    results: list[dict] = []
    for pdf_path in sorted(settings.resource_dir.glob("*.pdf")):
        cases = load_persisted_cases(settings, pdf_path.name)
        document = read_pdf_document(pdf_path)
        result = build_images_for_pdf(pdf_path, document.pages, cases, settings)
        results.append(
            {
                "pdf": pdf_path.name,
                "cases": len(cases),
                "images": result["image_count"],
                "image_disasters": result["image_disaster_count"],
            }
        )
        print(
            f"[DONE] {pdf_path.name} images={result['image_count']} "
            f"mappings={result['image_disaster_count']}",
            flush=True,
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
