"""回答与检索证据的一致性校验、思考痕迹识别与润色提示。"""

from __future__ import annotations

import re

from .models import RetrievalResult


_NUMBER_WITH_UNIT = re.compile(
    r"(?<!\d)(-?\d+(?:\.\d+)?)\s*(?:[-~—]\s*(-?\d+(?:\.\d+)?))?\s*"
    r"(℃|°C|摄氏度|mm|毫米|m/s|米/秒|级|站|hPa|百帕|%|cm|厘米|km)"
)
# 只匹配“共 N 次/起/场/个灾害/个过程”这类明确总量表述，避免“共 2 个市”误伤；
# 容忍 Markdown 加粗与“了”字（如“共发生 **6** 次灾害 / 共发生了 6 次灾害”）。
_TOTAL_COUNT_PATTERN = re.compile(
    r"共\s*(?:发生|有)?\s*了?\s*\*{0,2}\s*(\d+)\s*\*{0,2}\s*(?:次|起|场|个灾害|个过程)"
)


def verify_answer_against_evidence(
    answer: str,
    result: RetrievalResult,
    check_numbers: bool = True,
) -> bool:
    """内容级校验回答与检索证据的一致性（总量与数值）。

    参数说明：
        answer: 模型生成的回答文本。
        result: 本次检索证据。
        check_numbers: 是否校验带单位数值。相似个例类回答是参考分析型
            （含匹配分数/相似度百分比等），数值全等断言会误杀，可跳过；
            普通统计/实况类回答保持严格校验。
    返回：
        True 表示回答与证据一致；False 表示存在冲突，应重试或本地兜底。
    """
    if not answer:
        return False
    # 1. 数量断言：回答给出的“共 N 次/起/场”类总量必须都能在证据总量集合中找到。
    #    单窗口问题等价于原“全等”口径；比较/多目标问题允许同时出现多个时间窗总量。
    if result.cases or result.counts:
        total_counts = [
            int(match.group(1)) for match in _TOTAL_COUNT_PATTERN.finditer(answer)
        ]
        if total_counts:
            supported = _supported_total_counts(result)
            if any(count not in supported for count in total_counts):
                return False
    # 2. 数字断言：带单位的数值必须在指标值/区间中找到。
    #    相似个例类回答（check_numbers=False）跳过，避免“相似度 85%”这类
    #    分数被当作证据数值误杀。
    #    M4 放宽：用户问题原文中出现的带单位数值（当前事件实况，如 120~240 毫米）
    #    一并视为可支撑数值——回答引用问题自带数字不构成事实错误，不再误杀。
    if check_numbers:
        measured = _measured_numbers(answer)
        supported = _supported_metric_numbers(result)
        supported.update(_measured_numbers(result.question))
        if any(number not in supported for number in measured):
            return False
    return True


def _supported_total_counts(result: RetrievalResult) -> set[int]:
    """收集证据侧可支撑的总量数值集合（供多窗口答案子集匹配）。

    说明：
        - counts.total 与命中个例数 len(cases) 保持原单窗口口径；
        - 委派回复文本块（chunk_type=delegate_reply）与个例标题中的
          “共 N 次/起/场/个灾害/个过程”也被视为证据总量来源，
          使比较类答案（如 1 月 3 次 vs 7 月 6 次）不再被误杀。
    """
    supported: set[int] = set()
    if result.counts is not None:
        supported.add(int(result.counts.total))
    # 命中个例数始终可支撑“共 N 次/个”表述：当多窗口查询中确定性 counts
    # 被后一个时间窗覆盖（如比较问题最终 counts 为 7 月 total）时，
    # 另一个窗口的个例数仍应被认可，避免正确回答被误杀。
    supported.add(len(result.cases))
    for chunk in result.chunks:
        supported.update(
            int(match.group(1))
            for match in _TOTAL_COUNT_PATTERN.finditer(chunk.text)
        )
    for case in result.cases:
        supported.update(
            int(match.group(1))
            for match in _TOTAL_COUNT_PATTERN.finditer(case.title)
        )
    return supported


def _measured_numbers(answer: str) -> list[float]:
    """抽取回答中带单位的数值（区间取两端、去符号），用于与检索证据比对。"""
    numbers: list[float] = []
    for match in _NUMBER_WITH_UNIT.finditer(answer):
        numbers.append(abs(float(match.group(1))))
        if match.group(2) is not None:
            numbers.append(abs(float(match.group(2))))
    return numbers


def _supported_metric_numbers(result: RetrievalResult) -> set[float]:
    """汇总检索证据中所有可支撑的数值（结构化指标 + 原文文本块）。

    说明：Milvus 原文块同样是合法证据，站点级数值（如 303mm、46.8℃）
    往往只在原文中出现，若校验只看结构化指标会导致“丢字段”误判。
    """
    supported: set[float] = set()
    for case in result.cases:
        for metric in case.metrics:
            for value in (
                metric.value,
                metric.min_value,
                metric.max_value,
                metric.threshold,
            ):
                if value is not None:
                    supported.add(float(value))
            if metric.stat_count is not None:
                supported.add(float(metric.stat_count))
            supported.update(_scale_numbers(metric.scale))
    for chunk in result.chunks:
        supported.update(_measured_numbers(chunk.text))
    return supported


def _scale_numbers(scale: str) -> list[float]:
    """从等级文本（如“12级”）中提取数值。"""
    if not scale:
        return []
    return [
        float(match.group(1))
        for match in re.finditer(r"(\d+(?:\.\d+)?)", scale)
    ]


# 思考过程/自我修正痕迹标记：回答混入这些内容时触发润色净化，
# 避免模型把“重新审视/修正统计/最终结论”等推理叙述直接写进 content。
_REASONING_MARKERS = (
    "重新审视", "再次检查", "再核对", "修正统计",
    "排除的个例", "排除说明", "等等，", "让我重新",
    "自我修正", "又改口",
)


def _contains_reasoning_artifact(answer: str) -> bool:
    """判断回答是否混入思考过程/自我修正痕迹。

    说明：
        - 同一回答出现两个不同总量（如先写 6 次又改口 11 次）视为矛盾痕迹；
        - 命中思考类标记（重新审视/再次检查/修正后/最终结论等）也视为痕迹。
    参数说明：
        answer: 模型生成的回答文本。
    返回：
        True 表示混入思考痕迹，需要润色净化。
    """
    if not answer:
        return False
    counts = [
        int(match.group(1)) for match in _TOTAL_COUNT_PATTERN.finditer(answer)
    ]
    if len({value for value in counts if value > 0}) >= 2:
        return True
    return any(marker in answer for marker in _REASONING_MARKERS)


def _extract_final_conclusion(answer: str) -> str:
    """从回答末尾提取最终结论段，丢弃前置的思考/自我修正叙述。

    说明：
        依次取“最终结论 / 因此，总计 / 综上”最后一次出现的位置，
        从该位置截取到末尾；找不到任何标记时返回空串。
    参数说明：
        answer: 模型原始回答。
    返回：
        最终结论段文本；无标记时为空串。
    """
    last = -1
    for marker in ("最终结论", "因此，总计", "综上"):
        index = answer.rfind(marker)
        if index > last:
            last = index
    if last >= 0:
        return answer[last:].strip()
    return ""


def _polish_prompt(system_prompt: str) -> str:
    """构造润色提示：要求只输出最终结论正文，删除思考/修正叙述。

    参数说明：
        system_prompt: 原始系统提示词。
    返回：
        追加润色指令后的系统提示词。
    """
    return system_prompt + (
        "\n上一条回答混入了思考过程或自我修正叙述。请重新输出最终结论正文："
        "只保留结论、依据与证据引用，删除所有排除说明、重新审视、修正统计、"
        "再次检查等思考过程；数字只保留最终正确的数值，不要描述修正过程。"
    )
