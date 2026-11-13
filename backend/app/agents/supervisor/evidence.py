"""主 Agent（Supervisor）证据充分性判定：写死规则，不靠 LLM 拍脑袋。"""

from __future__ import annotations

from datetime import date
from typing import Any

from app.domain.taxonomy import SHANXI_CITIES
from app.services.query.models import CaseEvidence, ChunkEvidence


def judge_evidence_sufficient(
    slots: dict[str, Any],
    cases: list[CaseEvidence],
    chunks: list[ChunkEvidence],
) -> tuple[bool, str]:
    """按规则判定当前证据是否足以回答子任务。

    参数说明：
        slots: 意图槽位（disasters/regions/year/dates/metrics/location_question）。
        cases: PG 结构化个例证据。
        chunks: Milvus 文本块证据。
    返回：
        (是否充分, 判定说明)；充分时 reason 可作反思文本。
    """
    if not cases and not chunks:
        return False, "没有任何命中的个例或文本证据"

    # 1. 地点问句：必须有 location 或原文佐证（否则升级 Milvus 拿站点细节）。
    if slots.get("location_question"):
        has_location = any(
            metric.location for case in cases for metric in case.metrics
        )
        has_chunk_evidence = bool(chunks)
        if not (has_location or has_chunk_evidence):
            return False, "问题含地点问句，但结构化指标缺少 location 且无原文证据"
        # 地点粒度：城市级问句要求 location 能映射到市级，否则升级 Milvus 原文。
        if slots.get("location_level") == "city" and cases:
            if not _locations_contain_city(cases):
                return False, (
                    "问题要求市级地点，但命中指标 location 仅为站点/县级，"
                    "无市级映射，升级 Milvus 获取原文"
                )

    # 2. 指标问句：问题要求具体数值时，必须命中对应指标。
    metric_codes = slots.get("metric_codes") or []
    if metric_codes:
        covered = {
            metric.code for case in cases for metric in case.metrics
        }
        missing = [code for code in metric_codes if code not in covered]
        if missing and not chunks:
            return False, f"结构化指标缺少 {missing}，需要原文证据补充"

    # 3. 时间问句：问题含具体日期时，命中的个例时间窗应精确覆盖该日期。
    #    计数类问题的时间条件是月份/日期范围（非单日目标），跳过精确覆盖检查。
    if not slots.get("count_question"):
        target = _parse_date(slots.get("start_date"))
        if target and cases:
            if not any(_case_covers_date(case, target) for case in cases):
                return False, f"命中的个例未覆盖日期 {target.isoformat()}"
    # 3.1 年份问句：命中的个例应覆盖该年份。
    year = slots.get("year")
    if year and cases:
        if not any(case.start_date and case.start_date.year == year for case in cases):
            return False, f"命中的个例未覆盖年份 {year}"

    # 4. 灾种问句：问题含灾种时，命中个例应包含该灾种。
    disasters = slots.get("disasters") or []
    if disasters and cases:
        covered_disasters = {d for case in cases for d in case.disasters}
        if not any(d in covered_disasters for d in disasters):
            return False, f"命中的个例灾种 {covered_disasters} 未覆盖问题灾种 {disasters}"

    return True, "证据已覆盖问题关键槽位，可以进入合成"


def _parse_date(value: Any) -> date | None:
    """把 ISO 日期字符串或 date 对象统一为 date。

    参数说明：
        value: 意图槽位中的日期，可能是 ISO 字符串或 date。
    返回：
        date 对象；无法解析时返回 None。
    """
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _case_covers_date(case: CaseEvidence, target: date) -> bool:
    """判断个例起止时间窗是否覆盖目标日期。

    参数说明：
        case: 候选个例证据。
        target: 用户问题中的具体日期。
    返回：
        时间窗覆盖返回 True；起止日期缺失时返回 False（视为未覆盖）。
    """
    if not case.start_date or not case.end_date:
        return False
    return case.start_date <= target <= case.end_date


def _locations_contain_city(cases: list[CaseEvidence]) -> bool:
    """判断命中个例的指标 location 是否包含市级地名。

    参数说明：
        cases: PG 结构化个例证据列表。
    返回：
        存在包含市级地名的 location 返回 True，否则返回 False。
    """
    for case in cases:
        for metric in case.metrics:
            if not metric.location:
                continue
            if any(city in metric.location for city in SHANXI_CITIES):
                return True
    return False

