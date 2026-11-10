"""单 PDF Builder 集成测试。"""

import os
import sys
import unittest
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.pipeline import build_pdf
from app.core.config import Settings
from app.storage.initializer import initialize_storage
from app.storage.milvus.client import build_milvus_client


PDF_NAME = "FST2025-6.pdf"


@unittest.skipUnless(
    os.getenv("RUN_STORAGE_INTEGRATION") == "1",
    "设置 RUN_STORAGE_INTEGRATION=1 后运行 Builder 集成测试",
)
class TestBuildPdf(unittest.TestCase):
    """一个 PDF 应完整写入 PostgreSQL 与 Milvus，并可重复构建。"""

    def test_build_pdf_and_rebuild(self):
        """6 月 PDF 应产生 2 个个例、21 个文本块与对应向量。"""
        settings = Settings.from_env()
        initialize_storage(settings)
        pdf_path = settings.resource_dir / PDF_NAME

        first = build_pdf(pdf_path, settings, use_llm_metrics=False)
        second = build_pdf(pdf_path, settings, use_llm_metrics=False)

        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")
        self.assertEqual(first["case_count"], 2)
        self.assertEqual(first["chunk_count"], 21)
        self.assertEqual(second["case_count"], 2)
        self.assertEqual(second["chunk_count"], 21)

        with psycopg.connect(settings.postgres_dsn) as connection:
            cases = connection.execute(
                """
                SELECT case_code, title
                FROM case_record
                WHERE source_pdf = %s
                ORDER BY case_code
                """,
                (PDF_NAME,),
            ).fetchall()
            chunk_count = connection.execute(
                """
                SELECT count(*)
                FROM text_chunk c
                JOIN case_record r ON r.case_id = c.case_id
                WHERE r.source_pdf = %s
                """,
                (PDF_NAME,),
            ).fetchone()[0]
            metric_count = connection.execute(
                """
                SELECT count(*)
                FROM case_metric_value m
                JOIN case_record r ON r.case_id = m.case_id
                WHERE r.source_pdf = %s
                """,
                (PDF_NAME,),
            ).fetchone()[0]
            task_status = connection.execute(
                """
                SELECT status
                FROM build_task
                WHERE source_pdf = %s
                ORDER BY started_at DESC
                LIMIT 1
                """,
                (PDF_NAME,),
            ).fetchone()[0]

        self.assertEqual([row[0] for row in cases], ["2025-06-01", "2025-06-02"])
        self.assertEqual(chunk_count, 21)
        self.assertGreater(metric_count, 0)
        self.assertEqual(task_status, "done")

        client = build_milvus_client(settings)
        try:
            rows = client.query(
                collection_name="chunk_embedding",
                filter=f'case_code like "2025-06-%"',
                output_fields=["chunk_id", "case_code", "title"],
                limit=1000,
            )
        finally:
            client.close()
        self.assertEqual(len(rows), 21)


if __name__ == "__main__":
    unittest.main()
