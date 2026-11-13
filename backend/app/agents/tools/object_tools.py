"""确定性工具：对象存储图件装配（供 Object 子 Agent 调用）。"""

from __future__ import annotations

from typing import Any

from app.core.config import Settings
from app.services.query.evidence import load_image_evidence
from app.services.query.models import CaseEvidence
from app.storage.minio.objects import presigned_get_url
from app.storage.postgres.image_repository import find_images_for_cases
from app.agents.tools.schemas import ObjectLookupParams
from app.core.langfuse import traced_tool


@traced_tool("object_lookup_images", count_key="images")
def object_lookup_images(
    settings: Settings,
    params: ObjectLookupParams,
    image_finder: Any = find_images_for_cases,
    url_builder: Any = presigned_get_url,
) -> dict[str, Any]:
    """读取图件元数据并生成短期访问 URL。

    参数说明：
        settings: 项目配置。
        params: 图件查询参数（case_ids/disasters/max_images）。
        image_finder: 图件元数据查询函数（可注入便于测试）。
        url_builder: 预签名 URL 生成函数（可注入便于测试）。
    返回：
        {"images": [ImageEvidence.to_dict()...]}。
    """
    cases = [
        CaseEvidence(case_id=str(case_id), case_code="", title="",
                     start_date=None, end_date=None)
        for case_id in params.case_ids
    ]
    warnings: list[str] = []
    images = load_image_evidence(
        settings,
        cases,
        tuple(params.disasters),
        warnings,
        image_finder,
        url_builder,
        params.max_images,
    )
    return {"images": [image.to_dict() for image in images]}
