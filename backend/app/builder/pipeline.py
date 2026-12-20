"""单 PDF 构建流水线：解析、入库、向量化。"""

from __future__ import annotations

import uuid
from pathlib import Path

from app.core.config import Settings
from app.domain import (
    ParsedCase,
    TextChunk,
    apply_llm_fallback,
    associate_warnings_to_cases,
    dedupe_case_warnings,
    extract_metrics_hybrid,
    infer_report_month,
    parse_pdf_text,
    parse_pdf_warnings,
)
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.storage.initializer import initialize_storage
from app.storage.milvus.chunks import (
    delete_chunk_vectors,
    insert_chunk_vectors,
)
from app.storage.milvus.cases import delete_case_vectors
from app.storage.postgres.build_repository import (
    create_build_task,
    update_build_task,
)
from app.storage.postgres.case_repository import (
    delete_cases_by_source_pdf,
    find_case_ids_by_source_pdf,
    insert_parsed_case,
)
from app.storage.postgres.warning_repository import (
    delete_warnings_by_source_pdf,
    insert_warnings,
    link_case_warnings,
)

from .case_embedding import build_case_embeddings
from .images import build_images_for_pdf
from .metric_review import generate_metric_reviews
from .pdf_reader import read_pdf_document


def build_pdf(
    pdf_path: Path,
    settings: Settings | None = None,
    use_llm_metrics: bool = True,
) -> dict:
    """构建单个 PDF：领域解析 → PostgreSQL → 向量 → Milvus。

    参数说明：
        pdf_path: 源 PDF 路径。
        settings: 项目配置；为空时从 .env 读取。
        use_llm_metrics: 是否启用规则 + LLM 混合指标抽取。
    返回：
        构建数量、个例摘要与未匹配字典项。
    """
    settings = settings or Settings.from_env()
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF 不存在：{path}")

    init_result = initialize_storage(settings)
    if init_result.get("status") != "ok":
        raise RuntimeError(f"三存储初始化失败：{init_result}")

    task_id = create_build_task(settings, path.name)
    update_build_task(settings, task_id, "parsing")
    try:
        document = read_pdf_document(path)
        cases = parse_pdf_text(document.text, source_pdf=path.name)
        if not cases:
            raise RuntimeError(f"PDF 未解析出天气过程：{path.name}")
        _assign_case_codes(cases, path.name)
        if use_llm_metrics:
            for parsed_case in cases:
                parsed_case.metrics = extract_metrics_hybrid(parsed_case, use_llm=True)

        # ---- 预警结构化链路（P0~P3）：规则表格 + LLM 叙述兜底 -> 入库 -> 关联 ----
        warning_sections = parse_pdf_warnings(document.text, source_pdf=path.name)
        warning_sections = apply_llm_fallback(
            warning_sections,
            source_pdf=path.name,
            use_llm=use_llm_metrics,
        )
        all_warnings = [warning for sec in warning_sections for warning in sec.warnings]
        # 预分配 case_id：预警关联与个例入库共用同一标识。
        for parsed_case in cases:
            if not parsed_case.case.case_id:
                parsed_case.case.case_id = str(uuid.uuid4())
        case_summaries = [
            {
                "case_id": parsed_case.case.case_id,
                "start_date": parsed_case.case.start_date,
                "end_date": parsed_case.case.end_date,
                "disasters": [item.disaster_name for item in parsed_case.disasters],
                "regions": [item.region_name for item in parsed_case.regions],
            }
            for parsed_case in cases
        ]
        links = dedupe_case_warnings(
            associate_warnings_to_cases(all_warnings, case_summaries)
        )
        _attach_warning_chunks(cases, links, all_warnings)

        old_case_ids = find_case_ids_by_source_pdf(settings, path.name)
        delete_chunk_vectors(settings, old_case_ids)
        delete_case_vectors(settings, old_case_ids)
        delete_cases_by_source_pdf(settings, path.name)
        delete_warnings_by_source_pdf(settings, path.name)

        inserts = []
        review_count = 0
        warning_ids = insert_warnings(settings, all_warnings)
        for parsed_case in cases:
            inserts.append(insert_parsed_case(settings, parsed_case))
            review_count += generate_metric_reviews(settings, parsed_case)
        link_count = link_case_warnings(settings, links, warning_ids)
        update_build_task(settings, task_id, "pg_done", case_count=len(cases))

        chunks = [chunk for parsed_case in cases for chunk in parsed_case.chunks]
        embeddings = DashScopeEmbeddingClient(settings).embed_texts(
            [chunk.content for chunk in chunks]
        )
        vector_count = insert_chunk_vectors(settings, chunks, embeddings)
        case_vector_result = build_case_embeddings(settings, cases)
        update_build_task(settings, task_id, "vector_done", case_count=len(cases))
        image_result = build_images_for_pdf(path, document.pages, cases, settings)
        update_build_task(settings, task_id, "minio_done", case_count=len(cases))
        update_build_task(settings, task_id, "done", case_count=len(cases))

        return {
            "status": "ok",
            "pdf": path.name,
            "task_id": task_id,
            "case_count": len(cases),
            "warning_count": len(all_warnings),
            "warning_link_count": link_count,
            "chunk_count": len(chunks),
            "vector_count": vector_count,
            "case_vector_count": case_vector_result["case_vector_count"],
            "metric_review_count": review_count,
            "image_count": image_result["image_count"],
            "image_disaster_count": image_result["image_disaster_count"],
            "images": image_result["figures"],
            "cases": _case_summaries(cases),
            "inserts": inserts,
            "unresolved": _unresolved(inserts),
        }
    except Exception as exc:
        update_build_task(settings, task_id, "failed", error=str(exc)[:2000])
        raise


def _attach_warning_chunks(
    cases: list[ParsedCase],
    links: list,
    warnings: list,
) -> None:
    """把窗口内关联的预警拼成 warning 类型文本块挂到对应个例。

    目的（P0）：让预警原文（区域/内容）随个例进入 Milvus，检索时可命中
    "暴雪预警"等原文，而不仅依赖结构化上下文块。

    参数说明：
        cases: 已解析的个例列表（chunks 会被追加）。
        links: associate_warnings_to_cases 产出的关联列表。
        warnings: 该 PDF 解析出的全部预警。
    """
    warning_by_key = {
        (warning.issue_time.isoformat(), warning.warning_type, warning.level): warning
        for warning in warnings
        if warning.issue_time is not None
    }
    for parsed_case in cases:
        for link in links:
            if link.case_id != parsed_case.case.case_id or link.issue_time is None:
                continue
            warning = warning_by_key.get(
                (link.issue_time.isoformat(), link.warning_type, link.level)
            )
            if warning is None:
                continue
            variant = f"（{warning.variant}）" if warning.variant else ""
            content = (
                f"{warning.issue_time:%Y-%m-%d %H:%M} "
                f"{warning.warning_type}{warning.level}预警{variant}\n"
                f"预警区域：{warning.area_text or '未知'}\n"
                f"{warning.content or ''}"
            ).strip()
            seq = (
                sum(
                    1
                    for chunk in parsed_case.chunks
                    if chunk.chunk_type == "warning"
                )
                + 1
            )
            parsed_case.chunks.append(
                TextChunk(
                    chunk_type="warning",
                    content=content,
                    title=f"{parsed_case.case.title} -> 预警服务",
                    seq=seq,
                    case_id=parsed_case.case.case_id,
                    case_code=parsed_case.case.case_code,
                    char_count=len(content),
                )
            )


def _assign_case_codes(cases: list[ParsedCase], source_pdf: str) -> None:
    """按“年-月-当月序号”为每个个例分配稳定编码。"""
    report_month = infer_report_month(source_pdf)
    counters: dict[int, int] = {}
    for parsed_case in cases:
        case = parsed_case.case
        month = case.start_date.month if case.start_date else report_month
        if month is None:
            raise ValueError(f"无法确定个例月份：{case.title}")
        counters[month] = counters.get(month, 0) + 1
        year = case.year or 2025
        case.case_code = f"{year}-{month:02d}-{counters[month]:02d}"


def _case_summaries(cases: list[ParsedCase]) -> list[dict]:
    """生成便于人工核对的个例摘要。"""
    return [
        {
            "case_code": parsed_case.case.case_code,
            "title": parsed_case.case.title,
            "start_date": str(parsed_case.case.start_date or ""),
            "end_date": str(parsed_case.case.end_date or ""),
            "disasters": [item.disaster_name for item in parsed_case.disasters],
            "regions": [item.region_name for item in parsed_case.regions],
            "metric_count": len(parsed_case.metrics),
            "chunk_count": len(parsed_case.chunks),
        }
        for parsed_case in cases
    ]


def _unresolved(inserts: list[dict]) -> dict[str, list[str]]:
    """汇总未匹配到字典主键的灾种、区域与指标。"""
    return {
        "disasters": sorted(
            {item for insert in inserts for item in insert["unresolved_disasters"]}
        ),
        "regions": sorted(
            {item for insert in inserts for item in insert["unresolved_regions"]}
        ),
        "metrics": sorted(
            {item for insert in inserts for item in insert["unresolved_metrics"]}
        ),
    }
