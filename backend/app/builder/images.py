"""PDF 图片入库编排：裁剪结果上传对象存储并写入 PostgreSQL。"""

from __future__ import annotations

import uuid
from pathlib import Path

from app.core.config import Settings
from app.domain.models import ParsedCase
from app.storage.minio.objects import delete_prefix, put_bytes
from app.storage.postgres.image_repository import (
    delete_images_by_source_pdf,
    save_image_records,
)

from .image_extraction import ExtractedFigure, extract_pdf_figures
from .image_layout import caption_to_disasters


def build_images_for_pdf(
    pdf_path: Path,
    pages: tuple[str, ...],
    cases: list[ParsedCase],
    settings: Settings,
) -> dict:
    """构建一个 PDF 的图片对象与元数据。

    参数说明：
        pdf_path: 源 PDF 路径。
        pages: 每页文本。
        cases: 已完成 PG 入库并带 case_id/chunk_id 的个例。
        settings: 项目配置。
    返回：
        图片数量、图片-灾种映射数量与逐图摘要。
    """
    figures = extract_pdf_figures(pdf_path, pages, cases)
    source_stem = pdf_path.stem
    _clean_old_objects(settings, source_stem, cases)
    delete_images_by_source_pdf(settings, pdf_path.name)

    records: list[dict] = []
    summaries: list[dict] = []
    for figure in figures:
        parsed_case = cases[figure.case_index] if figure.case_index is not None else None
        case_code = parsed_case.case.case_code if parsed_case else None
        prefix = case_code or f"monthly-summary/{source_stem}"
        object_key = (
            f"{prefix}/{figure.image_type}/"
            f"p{figure.page_no:03d}_{figure.order:02d}.png"
        )
        put_bytes(
            settings,
            settings.object_bucket_images,
            object_key,
            figure.data,
        )
        disaster_names = (
            caption_to_disasters(
                figure.caption,
                {item.disaster_name for item in parsed_case.disasters},
                next(
                    (
                        item.disaster_name
                        for item in parsed_case.disasters
                        if item.is_primary
                    ),
                    None,
                ),
            )
            if parsed_case
            else []
        )
        image_id = str(uuid.uuid4())
        records.append(
            _image_record(
                figure,
                parsed_case,
                pdf_path.name,
                object_key,
                image_id,
                disaster_names,
                settings,
            )
        )
        summaries.append(
            {
                "image_id": image_id,
                "case_code": case_code or "monthly-summary",
                "page_no": figure.page_no,
                "image_type": figure.image_type,
                "caption": figure.caption,
                "object_key": object_key,
                "disaster_names": disaster_names,
            }
        )

    saved = save_image_records(settings, records)
    return {**saved, "figures": summaries}


def _clean_old_objects(
    settings: Settings,
    source_stem: str,
    cases: list[ParsedCase],
) -> None:
    """删除同一 PDF 旧个例与月度总结的图片对象。"""
    for parsed_case in cases:
        if parsed_case.case.case_code:
            delete_prefix(
                settings,
                settings.object_bucket_images,
                f"{parsed_case.case.case_code}/",
            )
    delete_prefix(
        settings,
        settings.object_bucket_images,
        f"monthly-summary/{source_stem}/",
    )


def _image_record(
    figure: ExtractedFigure,
    parsed_case: ParsedCase | None,
    source_pdf: str,
    object_key: str,
    image_id: str,
    disaster_names: list[str],
    settings: Settings,
) -> dict:
    """组装单条 image_metadata 入库记录。"""
    return {
        "image_id": image_id,
        "case_id": parsed_case.case.case_id if parsed_case else None,
        "chunk_id": figure.chunk_id,
        "image_type": figure.image_type,
        "minio_bucket": settings.object_bucket_images,
        "minio_object": object_key,
        "caption": figure.caption,
        "source_pdf": source_pdf,
        "source_page": figure.page_no,
        "disaster_names": disaster_names,
    }
