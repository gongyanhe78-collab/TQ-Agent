"""领域层：词表、数据模型与文本解析（零依赖，仅标准库）。"""

from .chunking import build_text_chunks
from .disaster_profile import DISASTER_METRIC_PROFILE, profile_for_disasters
from .llm_extractor import extract_metrics_hybrid, merge_metrics
from .metrics_parser import extract_metrics
from .models import (
    CaseDisaster,
    CaseMetricValue,
    CaseRecord,
    CaseRegion,
    CaseWarning,
    ImageMetadata,
    ParsedCase,
    TextChunk,
    Warning,
)
from .parsing import (
    extract_date_range,
    extract_disaster_types,
    infer_report_month,
    parse_pdf_text,
    split_processes,
    split_sections,
)
from .warnings import (
    WarningSection,
    apply_llm_fallback,
    associate_warnings_to_cases,
    compute_warning_phase,
    dedupe_case_warnings,
    parse_pdf_warnings,
    parse_warning_table,
    split_warning_parts,
)
from .taxonomy import (
    AREA_ALIASES,
    DISASTER_BROAD_TERMS,
    DISASTER_FAMILY,
    IMAGE_TYPES,
    METRIC_CATEGORIES,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
    TITLE_DISASTER_TERMS,
    expand_area,
    expand_disaster_family,
    find_metric_by_name,
    is_standard_disaster,
    scan_regions,
)

__all__ = [
    # 词表与映射
    "STANDARD_DISASTER_TYPES", "DISASTER_BROAD_TERMS", "DISASTER_FAMILY",
    "TITLE_DISASTER_TERMS", "SHANXI_CITIES", "AREA_ALIASES", "PROVINCE_ALIASES",
    "METRIC_DEFINITIONS", "METRIC_CATEGORIES", "IMAGE_TYPES",
    "expand_disaster_family", "is_standard_disaster", "expand_area",
    "scan_regions", "find_metric_by_name",
    # 数据模型
    "CaseRecord", "CaseDisaster", "CaseRegion", "CaseMetricValue",
    "TextChunk", "Warning", "CaseWarning", "ImageMetadata", "ParsedCase",
    # 解析
    "split_sections", "split_processes", "extract_date_range",
    "extract_disaster_types", "extract_metrics", "parse_pdf_text", "infer_report_month",
    "build_text_chunks",
    # 预警解析与三阶段关联
    "WarningSection", "split_warning_parts", "parse_warning_table",
    "parse_pdf_warnings", "apply_llm_fallback", "compute_warning_phase",
    "associate_warnings_to_cases", "dedupe_case_warnings",
    # 画像与混合抽取
    "DISASTER_METRIC_PROFILE", "profile_for_disasters",
    "extract_metrics_hybrid", "merge_metrics",
]
