"""核对单个 PDF 的源解析结果与数据库入库结果。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.pdf_reader import read_pdf_document
from app.core.config import Settings
from app.domain import parse_pdf_text
from app.storage.milvus.client import build_milvus_client


def main() -> int:
    """输出源 PDF、PostgreSQL 与 Milvus 的核对结果。"""
    parser = argparse.ArgumentParser(description="核对单 PDF 构建结果")
    parser.add_argument("pdf", help="PDF 文件路径")
    args = parser.parse_args()
    settings = Settings.from_env()
    pdf_path = Path(args.pdf)

    document = read_pdf_document(pdf_path)
    parsed = parse_pdf_text(document.text, source_pdf=pdf_path.name)
    with psycopg.connect(settings.postgres_dsn) as connection:
        db_cases = connection.execute(
            """
            SELECT case_code, title, start_date, end_date
            FROM case_record WHERE source_pdf = %s ORDER BY case_code
            """,
            (pdf_path.name,),
        ).fetchall()
        db_case_ids = [
            row[0]
            for row in connection.execute(
                "SELECT case_id::text FROM case_record WHERE source_pdf = %s ORDER BY case_code",
                (pdf_path.name,),
            ).fetchall()
        ]
        db_chunks = connection.execute(
            """
            SELECT r.case_code, c.chunk_type, count(*)
            FROM text_chunk c JOIN case_record r ON r.case_id = c.case_id
            WHERE r.source_pdf = %s GROUP BY r.case_code, c.chunk_type
            ORDER BY r.case_code, c.chunk_type
            """,
            (pdf_path.name,),
        ).fetchall()
        metric_rows = connection.execute(
            """
            SELECT r.case_code, count(*)
            FROM case_metric_value m JOIN case_record r ON r.case_id = m.case_id
            WHERE r.source_pdf = %s GROUP BY r.case_code ORDER BY r.case_code
            """,
            (pdf_path.name,),
        ).fetchall()
        noise_count = connection.execute(
            """
            SELECT count(*)
            FROM case_metric_value m JOIN case_record r ON r.case_id = m.case_id
            WHERE r.source_pdf = %s AND (
                m.source_text LIKE '%%TS 评分%%'
                OR m.source_text LIKE '%%模式预报%%'
                OR m.source_text LIKE '%%可降水量%%'
                OR m.source_text LIKE '%%均出现降温%%'
            )
            """,
            (pdf_path.name,),
        ).fetchone()[0]
        image_stats = connection.execute(
            """
            SELECT count(*),
                   count(*) FILTER (WHERE caption IS NOT NULL AND caption <> ''),
                   count(*) FILTER (WHERE case_id IS NULL)
            FROM image_metadata WHERE source_pdf = %s
            """,
            (pdf_path.name,),
        ).fetchone()
        image_disaster_count = connection.execute(
            """
            SELECT count(*)
            FROM image_disaster d
            JOIN image_metadata i ON i.image_id = d.image_id
            WHERE i.source_pdf = %s
            """,
            (pdf_path.name,),
        ).fetchone()[0]
        review_count = connection.execute(
            """
            SELECT count(*)
            FROM metric_review mr
            JOIN case_record r ON r.case_id = mr.case_id
            WHERE r.source_pdf = %s AND mr.status = 'pending'
            """,
            (pdf_path.name,),
        ).fetchone()[0]

    case_codes = [row[0] for row in db_cases]
    client = build_milvus_client(settings)
    try:
        vectors = client.query(
            collection_name="chunk_embedding",
            filter=f"case_code in {json.dumps(case_codes, ensure_ascii=False)}",
            output_fields=["chunk_id"],
            limit=10000,
        ) if case_codes else []
        case_vectors = client.query(
            collection_name="case_embedding",
            filter=f"case_id in {json.dumps(db_case_ids, ensure_ascii=False)}",
            output_fields=["case_id"],
            limit=1000,
        ) if db_case_ids else []
    finally:
        client.close()

    source_chunks = sum(len(case.chunks) for case in parsed)
    db_chunk_total = sum(row[2] for row in db_chunks)
    result = {
        "pdf": pdf_path.name,
        "source_case_count": len(parsed),
        "db_case_count": len(db_cases),
        "source_chunk_count": source_chunks,
        "db_chunk_count": db_chunk_total,
        "milvus_vector_count": len(vectors),
        "milvus_case_vector_count": len(case_vectors),
        "case_match": [case.case.title for case in parsed] == [row[1] for row in db_cases],
        "chunk_count_match": source_chunks == db_chunk_total,
        "cases": [
            {
                "case_code": row[0],
                "title": row[1],
                "start_date": str(row[2] or ""),
                "end_date": str(row[3] or ""),
                "metrics": dict(metric_rows).get(row[0], 0),
                "chunks": {
                    chunk_type: count
                    for case_code, chunk_type, count in db_chunks
                    if case_code == row[0]
                },
            }
            for row in db_cases
        ],
        "chunk_types": dict(
            Counter(
                chunk_type
                for _case_code, chunk_type, count in db_chunks
                for _ in range(count)
            )
        ),
        "noise_metric_count": noise_count,
        "image_count": image_stats[0],
        "image_caption_count": image_stats[1],
        "monthly_image_count": image_stats[2],
        "image_disaster_count": image_disaster_count,
        "metric_review_count": review_count,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["case_match"] and result["chunk_count_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
