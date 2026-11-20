"""问答上下文格式化、引用构造与合法性校验。"""

from __future__ import annotations

import re
from typing import Any

from .models import CaseEvidence, MetricEvidence, RetrievalResult

# 单个候选个例在上下文中展示的上限：命中数超过该值时展示前 N 个，
# 并在证据块末尾追加“另有 X 个未展示”的提示，避免模型误以为命中总数只有 N。
# 之前硬编码 cases[:8] 会把 2-3 月命中静默丢弃（如 13 个只展示 8 个），
# 导致结构化事实“必须等于 13”与证据块只有 8 个互相矛盾而拒绝回答。
MAX_CASES_IN_CONTEXT = 15

SYSTEM_PROMPT = """你是山西省气象灾害个例分析助手。
只能依据给定的结构化个例与文本证据回答，不得补充材料外事实。
回答中禁止出现任何引用编号（如 P1、C1、R1、I1）；引用出处一律用个例名称、
实际发生日期或原文标题表述，禁止输出 P1、C1 这类编号。
图件只在用户要求返回图片时给出图注与访问地址，不输出 I 类编号。
必须严格依据证据块内容回答，没有出现在证据块中的内容禁止使用。
每个事实都应能追溯到证据块中的个例或文本；没有证据时明确说明无法回答。
列举多个个例时必须给出个例名称或日期，不得只写编号。
个例的实际发生日期以证据块中的“日期”字段为准；列举个例时必须给出个例名称与实际发生日期，不得使用其他形式的时间编号。
结构化字段与文本冲突时，以文本原文为准并指出差异。
回答使用中文，先给结论，再给依据。
最终回答只输出结论正文：禁止出现思考过程、排除说明、重新审视、修正统计、自我修正或互相矛盾的总量表述（如先写 6 次又改口 11 次）。发现数字需要修正时，只输出修正后的最终数字，不要描述修正过程。"""

_CITATION_PATTERN = re.compile(r"[\[【]([RPIC]\d+)[\]】]")


def _phase_label(phase: str) -> str:
    """把预警阶段编码转为中文标签；未知阶段显示原值。"""
    return {
        "prior": "灾前",
        "during": "灾中",
        "post": "灾后",
        "monthly": "月度",
    }.get(phase, phase or "未知")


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


def _displayed_case_count(result: RetrievalResult) -> int:
    """计算本次证据块实际展示的候选个例数量（不超过上限）。

    参数说明：
        result: 已装载个例/文本/图件证据的检索结果。
    返回：
        证据块中实际展示的候选个例个数（min(len(cases), MAX_CASES_IN_CONTEXT)）。
    """
    return min(len(result.cases), MAX_CASES_IN_CONTEXT)


def build_context_blocks(
    result: RetrievalResult,
    max_context_chunks: int,
) -> list[str]:
    """把参照个例、候选个例与文本块格式化为模型上下文。"""
    blocks: list[str] = []
    for case in result.reference_cases[:1]:
        blocks.append(
            f"【相似参照】标题：{case.title}｜日期：{_date_range(case)}\n"
            f"灾种：{'、'.join(case.disasters) or '无'}；"
            f"区域：{'、'.join(case.regions) or '无'}\n"
            f"指标：{metric_summary(case) or '无'}"
        )
    displayed = result.cases[:MAX_CASES_IN_CONTEXT]
    for case in displayed:
        warning_text = "；".join(
            f"{item.issue_time} {item.warning_type}{item.level}"
            f"（{_phase_label(item.phase)}）"
            for item in case.warnings[:6]
        )
        blocks.append(
            f"【候选个例】标题：{case.title}｜日期：{_date_range(case)}\n"
            f"灾种：{'、'.join(case.disasters) or '无'}；"
            f"区域：{'、'.join(case.regions) or '无'}\n"
            f"指标：{metric_summary(case) or '无'}\n"
            f"预警：{warning_text or '无'}"
        )
    # 截断提示：命中数超过展示上限时明确告知模型总数与未展示数量，
    # 避免模型把“证据块只有 N 个”误当成“命中总数只有 N”而漏答。
    hidden = len(result.cases) - len(displayed)
    if hidden > 0:
        blocks.append(
            f"【提示】本次共命中 {len(result.cases)} 个候选个例，"
            f"证据块仅展示前 {len(displayed)} 个，另有 {hidden} 个未展示；"
            "回答中的灾害次数/个例总数仍以提示的总数为准。"
        )
    for chunk in result.chunks[:max_context_chunks]:
        blocks.append(
            f"【文本证据】标题：{chunk.title}\n"
            f"内容：{chunk.text}"
        )
    for image in result.images[:8]:
        blocks.append(
            f"【图件】所属个例：{image.case_id or '未知'}｜图注：{image.caption}\n"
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
        "\n证据块已按类型标注（【候选个例】【文本证据】【相似参照】【图件】）；"
        "回答中禁止出现任何引用编号（如 P1、C1、R1、I1），"
        "引用出处一律用个例名称、实际发生日期或原文标题表述。"
    )
    if retry:
        prompt += (
            "\n上一次回答引用了不存在的证据或缺少依据。"
            "请重新依据证据块内容组织回答，引用出处用个例名称、实际发生日期或原文标题表述，"
            "禁止输出引用编号，不得解释重试过程。"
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
        displayed_count = _displayed_case_count(result)
        # 展示数与总数对齐：全部展示时只约束总数；被截断时同时给出
        # 展示数与总数，避免“必须等于 case_count”与证据块编号数量矛盾。
        if displayed_count < case_count:
            facts.append(
                f"本次命中 {case_count} 个候选个例（证据块展示前 {displayed_count} 个，"
                f"另有 {case_count - displayed_count} 个未展示），"
                f"回答中的灾害次数/个例总数必须等于 {case_count}，"
                "不得自行推断、排除或增加任何命中的个例。"
            )
        else:
            facts.append(
                f"本次命中 {case_count} 个候选个例（详见下方证据块），"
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
    """构造可从回答反查的稳定证据编号（内部元数据，供引用校验与前端反查，不展示）。"""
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
        for index, case in enumerate(result.cases[:MAX_CASES_IN_CONTEXT], start=1)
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
    """校验回答引用是否全部来自本次返回的证据。

    设计说明（去编号输出）：
    - 模型被禁止在回答正文输出引用编号（如 P1/C1），合法回答通常没有编号；
    - 若模型仍输出编号，必须校验编号都在本次证据范围内，防止引用不存在的证据；
    - 无编号的回答视为通过（内容合法性由 verify_answer_against_evidence 做数值/标题/日期兜底校验）。
    """
    cited_ids = set(_CITATION_PATTERN.findall(answer))
    if not cited_ids:
        return True
    available_ids = {
        str(item["citation_id"])
        for item in citations
        if item.get("citation_id")
    }
    return cited_ids <= available_ids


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

