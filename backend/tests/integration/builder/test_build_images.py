"""PDF 图片入库集成测试。"""

import os
import sys
import unittest
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.builder.pipeline import build_pdf
from app.core.config import Settings
from app.storage.initializer import initialize_storage
from app.storage.minio.client import build_object_client


PDF_NAME = "FST2025-6.pdf"


@unittest.skipUnless(
    os.getenv("RUN_STORAGE_INTEGRATION") == "1",
    "设置 RUN_STORAGE_INTEGRATION=1 后运行图片集成测试",
)
class TestBuildImages(unittest.TestCase):
    """PDF 图件应写入 image_metadata、image_disaster 和 SeaweedFS。"""

    def test_build_pdf_writes_images_and_disaster_mapping(self):
        """6 月 PDF 的图片、图注、对象与灾种映射应完整落库。"""
        settings = Settings.from_env()
        initialize_storage(settings)
        pdf_path = settings.resource_dir / PDF_NAME

        result = build_pdf(pdf_path, settings, use_llm_metrics=False)

        self.assertGreater(result["image_count"], 0)
        self.assertGreater(result["image_disaster_count"], 0)

        with psycopg.connect(settings.postgres_dsn) as connection:
            image_count = connection.execute(
                "SELECT count(*) FROM image_metadata WHERE source_pdf = %s",
                (PDF_NAME,),
            ).fetchone()[0]
            caption_count = connection.execute(
                """
                SELECT count(*) FROM image_metadata
                WHERE source_pdf = %s AND caption IS NOT NULL AND caption <> ''
                """,
                (PDF_NAME,),
            ).fetchone()[0]
            mapping_count = connection.execute(
                """
                SELECT count(*)
                FROM image_disaster d
                JOIN image_metadata i ON i.image_id = d.image_id
                WHERE i.source_pdf = %s
                """,
                (PDF_NAME,),
            ).fetchone()[0]
            object_rows = connection.execute(
                """
                SELECT minio_object, case_id FROM image_metadata
                WHERE source_pdf = %s ORDER BY source_page, minio_object
                """,
                (PDF_NAME,),
            ).fetchall()

        self.assertEqual(image_count, result["image_count"])
        self.assertEqual(caption_count, image_count)
        self.assertEqual(mapping_count, result["image_disaster_count"])
        case_objects = [row[0] for row in object_rows if row[1] is not None]
        summary_objects = [row[0] for row in object_rows if row[1] is None]
        self.assertTrue(case_objects)
        self.assertTrue(all(key.startswith("2025-06-") for key in case_objects))
        self.assertTrue(all(key.startswith("monthly-summary/FST2025-6/") for key in summary_objects))

        client = build_object_client(settings)
        objects = list(
            client.list_objects(
                settings.object_bucket_images,
                prefix="",
                recursive=True,
            )
        )
        self.assertGreaterEqual(len(objects), image_count)
        response = client.get_object(
            settings.object_bucket_images,
            case_objects[0],
        )
        try:
            data = response.read(8)
        finally:
            response.close()
            response.release_conn()
        self.assertEqual(data, b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
