"""图片元数据与图片-灾种映射写入。"""

from __future__ import annotations

import psycopg
from psycopg.rows import dict_row

from app.core.config import Settings
from app.domain.taxonomy import expand_disaster_family


def find_images_for_cases(
    settings: Settings,
    case_ids: list[str],
    disaster_names: tuple[str, ...] = (),
    limit: int = 12,
) -> list[dict]:
    """读取查询个例关联的图件，并按灾种家族优先收紧范围。

    参数说明：
        settings: 项目配置。
        case_ids: PostgreSQL 已命中的个例标识。
        disaster_names: 用户问题中的灾种；为空时返回个例全部图件。
        limit: 单次回答最多返回的图件数。
    返回：
        图片元数据及其全部灾种标签，供运行期生成预签名 URL。
    """
    normalized_ids = [str(item) for item in dict.fromkeys(case_ids) if item]
    if not normalized_ids:
        return []
    expanded_disasters = [
        member
        for name in disaster_names
        for member in expand_disaster_family(name)
    ]
    expanded_disasters = list(dict.fromkeys(expanded_disasters))
    filter_by_disaster = bool(expanded_disasters)
    with psycopg.connect(settings.postgres_dsn, row_factory=dict_row) as connection:
        rows = connection.execute(
            """
            SELECT im.image_id::text AS image_id, im.case_id::text AS case_id,
                   im.image_type, im.minio_bucket, im.minio_object, im.caption,
                   COALESCE(
                       array_agg(DISTINCT dt.name ORDER BY dt.name)
                           FILTER (WHERE dt.name IS NOT NULL),
                       ARRAY[]::varchar[]
                   ) AS disasters
            FROM image_metadata im
            LEFT JOIN image_disaster ild ON ild.image_id = im.image_id
            LEFT JOIN disaster_type dt ON dt.disaster_id = ild.disaster_id
            WHERE im.case_id::text = ANY(%s)
              AND (
                  %s = FALSE OR EXISTS (
                      SELECT 1
                      FROM image_disaster fid
                      JOIN disaster_type fdt ON fdt.disaster_id = fid.disaster_id
                      WHERE fid.image_id = im.image_id
                        AND fdt.name = ANY(%s)
                  )
              )
            GROUP BY im.image_id, im.case_id, im.image_type,
                     im.minio_bucket, im.minio_object, im.caption, im.source_page
            ORDER BY im.source_page NULLS LAST, im.image_id
            LIMIT %s
            """,
            (
                normalized_ids,
                filter_by_disaster,
                expanded_disasters,
                max(1, limit),
            ),
        ).fetchall()
    return [dict(row) for row in rows]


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
