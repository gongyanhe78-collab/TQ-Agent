"""领域层数据模型：构建与运行时共用的结构化对象（零依赖，仅标准库）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional


@dataclass
class CaseRecord:
    """天气过程个例（对应 PG case_record 表）。

    参数说明：
        case_id: 个例唯一标识（UUID），入库时由存储层生成；解析阶段为 None。
        case_code: 个例编码，如 "2025-01-01"（年-月-当月序号）。
        title: 过程标题，如 "1 月 11日降雪天气过程"。
        source_pdf: 来源 PDF 文件名。
        source_pages: 页码范围，如 "3-6"；未知为 None。
        year: 年份。
        months: 涉及月份列表，如 [1, 2]。
        start_date: 过程开始日期。
        end_date: 过程结束日期。
        summary: 过程摘要（向量化来源之一）。
        weather_facts: 天气实况描述（向量化来源之一）。
        forecast_focus: 预报要点。
        circulation_desc: 环流形势描述。
        intensity_desc: 强度描述。
        confidence: 构建置信度（0~1，规则解析为 1.0，LLM 辅助时按情况降低）。
        created_at / updated_at: 入库时间戳，默认 None 由存储层填充。
    """

    title: str
    case_id: Optional[str] = None
    case_code: Optional[str] = None
    source_pdf: Optional[str] = None
    source_pages: Optional[str] = None
    year: Optional[int] = None
    months: list[int] = field(default_factory=list)
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    summary: str = ""
    weather_facts: str = ""
    forecast_focus: str = ""
    circulation_desc: str = ""
    intensity_desc: str = ""
    confidence: float = 1.0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class CaseDisaster:
    """个例-灾种关联（对应 PG case_disaster 表，支持多灾种）。

    参数说明：
        case_id: 个例标识，同 CaseRecord。
        disaster_name: 灾种名（标准灾种或宽泛词），如 "雨雪"。
        is_primary: 是否主灾种，一个过程仅一个主灾种。
        source_text: 判定依据原文（如标题片段），用于追溯。
    """

    disaster_name: str
    case_id: Optional[str] = None
    is_primary: bool = False
    source_text: str = ""


@dataclass
class CaseRegion:
    """个例-区域关联（对应 PG case_region 表）。

    参数说明：
        case_id: 个例标识。
        region_name: 区域名（城市/大区域/全省别名）。
        scope: 覆盖范围，"whole"（全省）或 "partial"（部分）。
        source_text: 原文依据。
    """

    region_name: str
    case_id: Optional[str] = None
    scope: str = "partial"
    source_text: str = ""


@dataclass
class CaseMetricValue:
    """个例指标值（对应 PG case_metric_value 表）。

    参数说明：
        case_id: 个例标识。
        metric_code: 指标 code（见 taxonomy.METRIC_DEFINITIONS）。
        value: 单值；区间形态时为代表性数值（可为 None）。
        min_value: 区间下限。
        max_value: 区间上限。
        scale: 等级，如 "13 级"、"8 级"。
        threshold: 统计阈值（如 17.2 m/s、5 级）。
        stat_count: 满足阈值的站/县数量。
        location: 极值站点/区域，如 "右玉"、"天镇"。
        occurred_on: 日期。
        stat_scope: 统计范围，如 "全省"。
        source_text: 原文，用于追溯与回显。
    """

    metric_code: str
    value: Optional[float] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    scale: Optional[str] = None
    threshold: Optional[float] = None
    stat_count: Optional[int] = None
    location: Optional[str] = None
    occurred_on: Optional[date] = None
    stat_scope: Optional[str] = None
    source_text: str = ""


@dataclass
class TextChunk:
    """个例文本分块（对应 PG text_chunk 表，向量化来源管理）。

    参数说明：
        case_id: 个例标识。
        case_code: 个例编码，如 "2025-01-01"；入库前可为 None。
        chunk_type: 分块类型：summary/weather_facts/circulation/forecast/warning。
        title: 层级标题，格式为“过程标题 -> 小节标题”，用于个例定位。
        seq: 块序号（同一类型内从 1 开始）。
        content: 分块文本内容。
        chunk_id: 分块标识，入库时生成。
        char_count: 字符数。
    """

    chunk_type: str
    content: str
    title: str = ""
    seq: int = 1
    case_id: Optional[str] = None
    case_code: Optional[str] = None
    chunk_id: Optional[str] = None
    char_count: Optional[int] = None


@dataclass
class Warning:
    """气象预警（对应 PG warning 表）。

    参数说明：
        warning_id: 预警标识，入库时生成。
        issue_time: 发布时间（精确到时分）。
        warning_type: 预警种类，如 "暴雨"、"大风"。
        level: 预警等级：蓝/黄/橙/红。
        variant: 状态标记，如 "变更"、"降级发布"、"解除"；无则 None。
        area_text: 预警区域原文。
        content: 预警内容。
        source_pdf: 来源 PDF 文件名。
        month_report: 所属月度报告，如 "2025-05"。
        is_attached: 是否已关联到个例。
    """

    warning_type: str
    level: str
    issue_time: Optional[datetime] = None
    warning_id: Optional[str] = None
    variant: Optional[str] = None
    area_text: str = ""
    content: str = ""
    source_pdf: Optional[str] = None
    month_report: Optional[str] = None
    is_attached: bool = False


@dataclass
class CaseWarning:
    """个例-预警关联（对应 PG case_warning 表）。

    参数说明：
        case_id: 个例标识。
        warning_type/level/issue_time: 预警标识信息，入库时由 warning_id 替代。
        relation: 关联方式：explicit（显式）/temporal（时间窗）/monthly（月度兜底）。
        phase: 三阶段划分：prior（灾前）/during（灾中）/post（灾后）/monthly（月度兜底）。
        confidence: 关联置信度（0~1）。
        source_text: 关联依据原文。
    """

    warning_type: str
    level: str
    issue_time: Optional[datetime] = None
    case_id: Optional[str] = None
    relation: str = "temporal"
    phase: str = "monthly"
    confidence: float = 0.5
    source_text: str = ""


@dataclass
class ImageMetadata:
    """图件元数据（对应 PG image_metadata 表，MinIO 对象索引）。

    参数说明：
        case_id: 个例标识。
        image_type: 图件类型（taxonomy.IMAGE_TYPES 之一）。
        caption: 图注原文。
        source_pdf / source_page: 来源 PDF 文件名与页码。
        image_id: 图件标识，入库时生成。
        chunk_id: 关联文本分块（可选）。
        minio_bucket / minio_object: MinIO 桶名与对象键，入库时生成。
        disaster_names: 图片关联的灾种名列表，用于写入 image_disaster。
    """

    image_type: str
    caption: str = ""
    case_id: Optional[str] = None
    source_pdf: Optional[str] = None
    source_page: Optional[int] = None
    image_id: Optional[str] = None
    chunk_id: Optional[str] = None
    minio_bucket: Optional[str] = None
    minio_object: Optional[str] = None
    disaster_names: list[str] = field(default_factory=list)


@dataclass
class ParsedCase:
    """一个天气过程的完整解析结果（构建器入库前的中介对象）。

    参数说明：
        case: 个例主体。
        full_text: 过程完整正文（LLM 指标抽取与分块向量化使用）。
        disasters: 灾种关联列表。
        regions: 区域关联列表。
        metrics: 指标值列表。
        chunks: 文本分块列表。
        warnings: 预警关联列表。
        images: 图件元数据列表。
    """

    case: CaseRecord
    full_text: str = ""
    disasters: list[CaseDisaster] = field(default_factory=list)
    regions: list[CaseRegion] = field(default_factory=list)
    metrics: list[CaseMetricValue] = field(default_factory=list)
    chunks: list[TextChunk] = field(default_factory=list)
    warnings: list[CaseWarning] = field(default_factory=list)
    images: list[ImageMetadata] = field(default_factory=list)
