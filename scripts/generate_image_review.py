"""生成图片类型人工抽检清单。"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.image_review import image_type_review_priority
from app.core.config import Settings


def main() -> int:
    """查询图片并按置信层级生成 Markdown 抽检清单。"""
    settings = Settings.from_env()
    with psycopg.connect(settings.postgres_dsn) as connection:
        rows = connection.execute(
            """
            SELECT source_pdf, source_page, image_type, caption
            FROM image_metadata ORDER BY source_pdf, source_page, minio_object
            """
        ).fetchall()
    rows = [
        (*row, image_type_review_priority(str(row[3] or "")))
        for row in rows
    ]
    counts = Counter(row[4] for row in rows)
    review_rows = [row for row in rows if row[4] in {"low", "medium"}]

    lines = [
        "# 2026-11-11 图片类型人工抽检清单",
        "",
        "> 由图注关键词自动生成；`low` 为模式/预报检验类图件，`medium` 为泛化环流形势图，建议优先人工确认。",
        "",
        "## 统计",
        "",
        f"- high：{counts.get('high', 0)}",
        f"- medium：{counts.get('medium', 0)}",
        f"- low：{counts.get('low', 0)}",
        "",
        "## 待抽检图片",
        "",
        "| PDF | 页码 | 当前类型 | 置信 | 图注 |",
        "|---|---:|---|---|---|",
    ]
    for source_pdf, page_no, image_type, caption, priority in review_rows:
        safe_caption = str(caption or "").replace("|", "\\|")
        lines.append(
            f"| {source_pdf} | {page_no} | {image_type} | {priority} | {safe_caption} |"
        )
    output = Path(settings.project_root) / "DEV-DOC" / "2026-11-11-image-type-review.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written {output} review_rows={len(review_rows)} counts={dict(counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
