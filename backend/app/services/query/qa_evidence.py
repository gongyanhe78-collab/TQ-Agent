"""问答上下文格式化、引用构造与合法性校验。"""

from __future__ import annotations

import re
from typing import Any

from .models import CaseEvidence, MetricEvidence, RetrievalResult

SYSTEM_PROMPT = """你是山西省气象灾害个例分析助手。
只能依据给定的结构化个例与文本证据回答，不得补充材料外事实。
文本证据使用 [C1]、[C2] 引用，结构化个例和指标使用 [P1]、[P2] 引用。
图件使用 [I1]、[I2] 引用；用户要求返回图片时，必须给出图注并标注对应的 [I] 引用。
相似查询中的参照个例使用 [R1] 引用，候选个例继续使用 [P1]、[P2] 引用。
必须严格使用证据块开头给出的编号，没有出现在证据块中的编号禁止使用。
文本块只能标成 [C]，个例引用只能标成 [P] 或 [R]，不得把个例引用标成 [C]。
每个事实后必须给出证据编号；没有证据时明确说明无法回答。
禁止单独罗列或枚举引用编号（如“P1、P2、P3”）；引用编号只能紧跟具体事实后使用；
列举多个个例时必须给出个例名称或日期，不得只写 P1、P2 等编号。
个例的实际发生日期以证据块中的“日期”字段为准；列举个例时必须给出个例名称与实际发生日期，不得使用其他形式的时间编号。
结构化字段与文本冲突时，以文本原文为准并指出差异。
回答使用中文，先给结论，再给依据。"""

_CITATION_PATTERN = re.compile(r"[\[【]([RPIC]\d+)[\]】]")


def _date_range(case: CaseEvidence) -> str:
    """把个例实际发生起止日期格式化为可读文本；无日期时返回“日期未知”。

    参数说明：
        case: 个例证据，使用 start_date/end_date 字段。
    返回：
        实际发生日期文本（同日只显示一天，跨日显示 start~end）。
    """
    if case.start_date and case.end_date:
        if case.start_date == case.end_date:
            return case.start_date.isoformat()
        return f"{case.start_date.isoformat()}~{case.end_date.isoformat()}"
    if case.start_date:
        return f"{case.start_date.isoformat()} 起"
    if case.end_date:
        return f"{case.end_date.isoformat()} 止"
    return "日期未知"


def build_context_blocks(
    result: RetrievalResult,
    max_context_chunks: int,
) -> list[str]:
    """把参照个例、候选个例与文本块格式化为模型上下文。"""
    blocks: list[str] = []
    for index, case in enumerate(result.reference_cases[:1], start=1):
        blocks.append(
            f"【R{index}】相似参照个例｜标题：{case.title}｜日期：{_date_range(case)}\n"
            f"灾种：{'、'.join(case.disasters) or '无'}；"
            f"区域：{'、'.join(case.regions) or '无'}\n"
            f"指标：{metric_summary(case) or '无'}"
        )
    for index, case in enumerate(result.cases[:8], start=1):
        warning_text = "；".join(
            f"{item.issue_time} {item.warning_type}{item.level}"
            for item in case.warnings[:4]
        )
        blocks.append(
            f"【P{index}】标题：{case.title}｜日期：{_date_range(case)}\n"
            f"灾种：{'、'.join(case.disasters) or '无'}；"
            f"区域：{'、'.join(case.regions) or '无'}\n"
            f"指标：{metric_summary(case) or '无'}\n"
            f"预警：{warning_text or '无'}"
        )
    for index, chunk in enumerate(result.chunks[:max_context_chunks], start=1):
        blocks.append(
            f"【C{index}】标题：{chunk.title}\n"
            f"内容：{chunk.text}"
        )
    for index, image in enumerate(result.images[:8], start=1):
        blocks.append(
            f"【I{index}】所属个例：{image.case_id or '未知'}｜图注：{image.caption}\n"
            f"访问地址：{image.url}"
        )
    return blocks


def build_system_prompt(
    result: RetrievalResult,
    max_context_chunks: int,
    retry: bool = False,
) -> str:
    """按本次实际证据生成动态引用约束。"""
    prompt = SYSTEM_PROMPT
    facts = build_structured_facts(result)
    if facts:
        prompt += "\n" + facts
    if result.route == "similar_cases" and not result.chunks:
        prompt += "\n本次仅为相似个例检索，没有文本块，不得输出任何 [C] 引用。"
    prompt += (
        "\n引用编号已在各证据块开头标注（如【P1】【C1】），"
        "回答时只许使用证据块中实际出现的编号，禁止编造编号；"
        "引用编号必须紧跟具体事实后使用，禁止把编号单独罗列或连写成一串。"
    )
    if retry:
        prompt += (
            "\n上一次回答使用了不存在的引用编号或缺少引用。"
            "请只使用证据块中出现的引用编号重新回答，不得解释重试过程。"
        )
    return prompt


def build_structured_facts(result: RetrievalResult) -> str:
    """生成确定性结构化事实，约束模型不得自由推断命中数量。

    参数说明：
        result: 已装载个例/文本/图件证据的检索结果。
    返回：
        可追加到系统提示词的确定性事实文本；无候选个例时返回空串。
    """
    facts: list[str] = []
    case_count = len(result.cases)
    if case_count:
        facts.append(
            f"本次命中 {case_count} 个候选个例（编号见下方证据块），"
            f"回答中的灾害次数/个例总数必须等于 {case_count}，"
            "不得自行推断、排除或增加任何命中的个例。"
        )
    if result.counts and result.counts.total > 0:
        group_text = "；".join(
            f"{item.key} {item.count}次" for item in result.counts.groups[:10]
        )
        suffix = f"，分组：{group_text}" if group_text else ""
        facts.append(
            f"本次统计共 {result.counts.total} 次灾害过程（确定性 PG 计数）{suffix}。"
            "回答中的灾害次数必须等于该总数，不得自行推断、排除或增加。"
        )
    return "\n".join(facts)


def build_citations(
    result: RetrievalResult,
    max_context_chunks: int,
) -> list[dict[str, Any]]:
    """构造可从回答反查的稳定证据编号。"""
    citations = [
        {
            "citation_id": f"R{index}",
            "case_id": case.case_id,
            "case_code": case.case_code,
            "title": case.title,
            "evidence_type": "reference_case",
        }
        for index, case in enumerate(result.reference_cases[:1], start=1)
    ]
    citations.extend([
        {
            "citation_id": f"P{index}",
            "case_id": case.case_id,
            "case_code": case.case_code,
            "title": case.title,
            "evidence_type": "structured_case",
        }
        for index, case in enumerate(result.cases[:8], start=1)
    ])
    citations.extend([
        {
            "citation_id": f"C{index}",
            "chunk_id": chunk.chunk_id,
            "case_code": chunk.case_code,
            "title": chunk.title,
            "evidence_type": "text_chunk",
        }
        for index, chunk in enumerate(result.chunks[:max_context_chunks], start=1)
    ])
    citations.extend([
        {
            "citation_id": f"I{index}",
            "image_id": image.image_id,
            "case_id": image.case_id,
            "caption": image.caption,
            "evidence_type": "image",
        }
        for index, image in enumerate(result.images[:8], start=1)
    ])
    return citations


def citations_supported(answer: str, citations: list[dict[str, Any]]) -> bool:
    """校验回答引用是否全部来自本次返回的证据。"""
    cited_ids = set(_CITATION_PATTERN.findall(answer))
    available_ids = {
        str(item["citation_id"])
        for item in citations
        if item.get("citation_id")
    }
    return bool(cited_ids and cited_ids <= available_ids)


def metric_summary(case: CaseEvidence) -> str:
    """压缩个例指标，控制模型上下文长度，同时保留地点/日期/站数关键字段。

    丢字段根因修复（方案 A）：location/occurred_on/stat_count 是回答
    “哪个市/哪一天/多少站”类问题必需的信息，必须随指标一起进入上下文。
    示例输出：最高气温=46.8℃（介休樊王，2023-07-29）
    """
    items: list[str] = []
    for metric in case.metrics[:12]:
        value = _metric_value_text(metric)
        detail: list[str] = []
        if metric.location:
            detail.append(metric.location)
        if metric.occurred_on:
            detail.append(metric.occurred_on.isoformat())
        if metric.stat_count is not None:
            detail.append(f"{metric.stat_count}站")
        if detail:
            items.append(f"{metric.name}={value}（{'，'.join(detail)}）")
        else:
            items.append(f"{metric.name}={value}")
    return "；".join(items)


def _metric_value_text(metric: MetricEvidence) -> str:
    """把指标值形态压缩为可读文本。"""
    if metric.value is not None:
        return f"{metric.value:g}{metric.unit}"
    if metric.min_value is not None or metric.max_value is not None:
        left = f"{metric.min_value:g}" if metric.min_value is not None else "?"
        right = f"{metric.max_value:g}" if metric.max_value is not None else "?"
        return f"{left}~{right}{metric.unit}"
    if metric.scale:
        return metric.scale
    if metric.threshold is not None and metric.stat_count is not None:
        return f"≥{metric.threshold:g}℃ {metric.stat_count}站"
    return "已提取"

