"""图片元数据与图片-灾种映射写入。"""

from __future__ import annotations

import psycopg

from app.core.config import Settings


def delete_images_by_source_pdf(settings: Settings, source_pdf: str) -> int:
    """删除某个 PDF 的旧图片元数据，image_disaster 由外键级联清理。"""
    with psycopg.connect(settings.postgres_dsn) as connection:
        cursor = connection.execute(
            "DELETE FROM image_metadata WHERE source_pdf = %s",
            (source_pdf,),
        )
        return int(cursor.rowcount)


def save_image_records(settings: Settings, records: list[dict]) -> dict:
    """批量写入 image_metadata 与 image_disaster。

    参数说明：
        settings: 项目配置。
        records: 图片记录；每项包含 image_id/case_id/chunk_id/image_type/
            minio_bucket/minio_object/caption/source_pdf/source_page/disaster_names。
    返回：
        image_count、image_disaster_count 与未匹配灾种。
    """
    unresolved: set[str] = set()
    mapping_count = 0
    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            for record in records:
                cursor.execute(
                    """
                    INSERT INTO image_metadata
                        (image_id, case_id, chunk_id, image_type, minio_bucket,
                         minio_object, caption, source_pdf, source_page)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        record["image_id"],
                        record.get("case_id"),
                        record.get("chunk_id"),
                        record["image_type"],
                        record["minio_bucket"],
                        record["minio_object"],
                        record.get("caption"),
                        record["source_pdf"],
                        record.get("source_page"),
                    ),
                )
                for disaster_name in dict.fromkeys(record.get("disaster_names") or []):
                    disaster_id = _lookup_disaster(cursor, disaster_name)
                    if disaster_id is None:
                        unresolved.add(disaster_name)
                        continue
                    cursor.execute(
                        """
                        INSERT INTO image_disaster (image_id, disaster_id)
                        VALUES (%s, %s)
                        ON CONFLICT (image_id, disaster_id) DO NOTHING
                        """,
                        (record["image_id"], disaster_id),
                    )
                    mapping_count += 1
    return {
        "image_count": len(records),
        "image_disaster_count": mapping_count,
        "unresolved_disasters": sorted(unresolved),
    }


def _lookup_disaster(cursor, name: str) -> int | None:
    """按灾种 code/name 查询 disaster_id。"""
    cursor.execute(
        "SELECT disaster_id FROM disaster_type WHERE code = %s OR name = %s LIMIT 1",
        (name, name),
    )
    row = cursor.fetchone()
    return int(row[0]) if row else None
