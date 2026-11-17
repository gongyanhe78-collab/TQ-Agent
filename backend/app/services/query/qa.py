"""证据约束的问答编排：检索、提示词构造、模型调用与本地降级。

QuestionAnswerAgent.synthesize() 公开给定 RetrievalResult 的合成能力，
供 Supervisor 主 Agent 在 agent 循环产出证据后复用（不重复走检索）。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from app.services.query.intent import is_count_question

from .models import RetrievalResult
from .qa_evidence import (
    MAX_CASES_IN_CONTEXT,
    build_citations,
    build_context_blocks,
    build_system_prompt,
    citations_supported,
    metric_summary,
)


# 带单位数值：支持“8-10级/50-100mm/0.1~150.4毫米”区间，区间取两端（避免 -10/-100 伪影）。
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


class QuestionAnswerAgent:
    """执行检索增强问答，并在模型不可用时返回可追溯证据。

    参数说明：
        retrieval: 具备 retrieve(question, filters=None, top_k=...) 方法的检索服务。
        chat: 具备 is_available/answer 方法的对话模型客户端。
        max_context_chunks: 单次交给模型的最大证据数。
    """

    def __init__(self, retrieval: Any, chat: Any, max_context_chunks: int = 6):
        self.retrieval = retrieval
        self.chat = chat
        self.max_context_chunks = max(1, max_context_chunks)

    def answer(
        self,
        question: str,
        filters: Any | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """执行一次非流式问答（检索 + 合成）。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters，显式覆盖文本推断。
            top_k: 检索候选数。
        """
        result = self.retrieval.retrieve(question, filters=filters, top_k=top_k)
        return self.synthesize(result)

    def synthesize(self, result: RetrievalResult) -> dict[str, Any]:
        """基于给定检索结果合成回答（供 Supervisor 复用）。

        参数说明：
            result: 已装载个例/文本/图件证据的检索结果。
        """
        if not result.has_evidence:
            return self._no_evidence_response(result)

        context = build_context_blocks(result, self.max_context_chunks)
        answer = ""
        llm_used = False
        llm_status = "unavailable"
        if self._chat_available():
            try:
                citations = build_citations(result, self.max_context_chunks)
                system_prompt = build_system_prompt(result, self.max_context_chunks)
                answer = self.chat.answer(
                    question=result.question,
                    system_prompt=system_prompt,
                    context_blocks=context,
                ).strip()
                invalid_reason = ""
                if answer and not citations_supported(answer, citations):
                    invalid_reason = "invalid_citations"
                elif answer and not verify_answer_against_evidence(answer, result):
                    invalid_reason = "invalid_content"
                if invalid_reason:
                    llm_status = invalid_reason
                    answer = self.chat.answer(
                        question=result.question,
                        system_prompt=build_system_prompt(
                            result,
                            self.max_context_chunks,
                            retry=True,
                        ),
                        context_blocks=context,
                    ).strip()
                    if not citations_supported(answer, citations):
                        result.warnings.append("模型引用校验失败，已使用本地证据兜底")
                        answer = ""
                    elif not verify_answer_against_evidence(answer, result):
                        result.warnings.append("模型回答内容与证据不一致，已使用本地证据兜底")
                        answer = ""
                # 润色净化：回答混入思考过程/自我修正时二次生成或确定性提取，
                # 保证最终输出只含结论正文（配合提示词补强，治本 B 层）。
                answer = self._clean_reasoning_artifacts(result, context, answer)
                llm_used = bool(answer)
                llm_status = "ok" if answer else llm_status
                if not answer and llm_status in ("invalid_citations", "invalid_content"):
                    result.warnings.append("严格重试后仍未通过校验")
            except Exception as exc:
                llm_status = f"error:{type(exc).__name__}"
        if not answer:
            answer = self.fallback_answer(result)
        return self._response(result, answer, llm_used, llm_status)

    def synthesize_stream(self, result: RetrievalResult) -> Iterator[dict[str, Any]]:
        """流式合成最终回答（供 Supervisor 流式路径使用）。

        与 synthesize 的区别：逐段调用 chat.stream_answer 边生成边 yield 增量，
        不做“失败重试”（重试会重复输出已展示的文本），校验失败仅追加 warning
        并保留模型原文（乐观流式），避免页面退化。

        参数说明：
            result: 已装配证据的检索结果。
        Yields:
            先逐条 {"delta": text}（回答增量/兜底文本），最后一条
            {"response": {...}} 为与 synthesize 兼容的完整响应字典。
        """
        if not result.has_evidence:
            response = self._no_evidence_response(result)
            yield {"delta": response["answer"]}
            yield {"response": response}
            return

        context = build_context_blocks(result, self.max_context_chunks)
        system_prompt = build_system_prompt(result, self.max_context_chunks)
        text_parts: list[str] = []
        llm_used = False
        llm_status = "unavailable"
        if self._chat_available() and hasattr(self.chat, "stream_answer"):
            try:
                for delta in self.chat.stream_answer(
                    question=result.question,
                    system_prompt=system_prompt,
                    context_blocks=context,
                ):
                    if delta:
                        text_parts.append(delta)
                        yield {"delta": delta}
                llm_used = bool(text_parts)
                llm_status = "ok" if text_parts else "empty"
            except Exception as exc:
                llm_status = f"error:{type(exc).__name__}"
        answer = "".join(text_parts).strip()
        if answer:
            # 乐观流式校验：不重试，仅把校验结果作为 warning 追加给用户提示。
            citations = build_citations(result, self.max_context_chunks)
            if not citations_supported(answer, citations):
                result.warnings.append("模型回答引用校验未通过，引用数据请以证据为准。")
            elif not verify_answer_against_evidence(answer, result):
                result.warnings.append("模型回答与检索证据不一致，引用数据请以证据为准。")
            # 润色净化：流式草稿可能混入思考过程，只替换最终 answer；
            # supervisor 流式对账会以 answer_reset + 重放覆盖页面草稿。
            answer = self._clean_reasoning_artifacts(result, context, answer)
        if not answer:
            answer = self.fallback_answer(result)
            yield {"delta": answer}
        yield {"response": self._response(result, answer, llm_used, llm_status)}

    def stream_answer(
        self,
        question: str,
        filters: Any | None = None,
        top_k: int = 10,
    ) -> Iterator[dict[str, Any]]:
        """输出检索事件、文本增量事件与完成事件。

        参数说明：
            question: 用户问题。
            filters: 可选 QueryFilters。
            top_k: 检索候选数。
        """
        result = self.retrieval.retrieve(question, filters=filters, top_k=top_k)
        yield {"type": "retrieval", **result.to_dict()}
        if not result.has_evidence:
            response = self._no_evidence_response(result)
            yield {"type": "delta", "text": response["answer"]}
            yield {"type": "done", **self._stream_done_payload(response)}
            return

        context = build_context_blocks(result, self.max_context_chunks)
        system_prompt = build_system_prompt(result, self.max_context_chunks)
        text_parts: list[str] = []
        llm_used = False
        llm_status = "unavailable"
        try:
            if self._chat_available() and hasattr(self.chat, "stream_answer"):
                for delta in self.chat.stream_answer(
                    question=question,
                    system_prompt=system_prompt,
                    context_blocks=context,
                ):
                    if delta:
                        text_parts.append(delta)
                        yield {"type": "delta", "text": delta}
                llm_used = bool(text_parts)
                llm_status = "ok" if text_parts else "empty"
        except Exception as exc:
            llm_status = f"error:{type(exc).__name__}"

        if not text_parts:
            fallback = self.fallback_answer(result)
            text_parts.append(fallback)
            yield {"type": "delta", "text": fallback}
        response = self._response(
            result,
            "".join(text_parts),
            llm_used,
            llm_status,
        )
        yield {"type": "done", **self._stream_done_payload(response)}

    def fallback_answer(self, result: RetrievalResult) -> str:
        """在模型不可用或校验失败时仅整理检索证据，不生成材料外事实。"""
        # 计数类问题直接模板化，避免大模型自由计数出错（如“共 4 次”）。
        if is_count_question(result.question) and (result.cases or result.counts):
            total = result.counts.total if result.counts else len(result.cases)
            lines = [f"共发生 {total} 次灾害，分别是："]
            if result.counts and result.counts.groups:
                group_text = "；".join(
                    f"{item.key} {item.count}次" for item in result.counts.groups[:10]
                )
                lines.append(f"分组统计：{group_text}")
            for index, case in enumerate(result.cases[:MAX_CASES_IN_CONTEXT], start=1):
                date_range = ""
                if case.start_date:
                    date_range = (
                        f"（{case.start_date.isoformat()}"
                        f"~{case.end_date.isoformat() if case.end_date else ''}）"
                    )
                # 1a 修复：兜底清单不再用 [P1]~[Pn] 做列表标记（用户页面仍回显 P 编号），
                # 改为纯序号 + 个例名称/日期，引用编号只跟在具体事实后。
                lines.append(f"{index}. {case.title}{date_range}")
            # 截断提示：命中数超过展示上限时告知用户还有未列出的个例。
            hidden = len(result.cases) - min(len(result.cases), MAX_CASES_IN_CONTEXT)
            if hidden > 0:
                lines.append(f"另有 {hidden} 个未列出（共 {len(result.cases)} 个）。")
            lines.append("以上为 PostgreSQL 结构化个例统计，未使用模型扩写。")
            return "\n".join(lines)
        if not result.chunks:
            lines: list[str] = []
            if result.reference_cases:
                lines.append("已检索到以下相似参照个例：")
                for index, case in enumerate(result.reference_cases[:1], start=1):
                    metric_text = metric_summary(case)
                    lines.append(
                        f"[R{index}] {case.title}：{metric_text or '暂无结构化指标'}"
                    )
            if result.cases:
                lines.append("已检索到以下候选个例：")
                for index, case in enumerate(result.cases[:5], start=1):
                    metric_text = metric_summary(case)
                    lines.append(
                        f"[P{index}] {case.title}：{metric_text or '暂无结构化指标摘录'}"
                    )
            if lines:
                lines.append("以上为 PostgreSQL 结构化事实摘录，未使用模型扩写。")
                return "\n".join(lines)
            return "没有检索到足以回答该问题的证据。"

        lines = ["已检索到以下相关证据："]
        for index, chunk in enumerate(result.chunks[: self.max_context_chunks], start=1):
            text = " ".join(chunk.text.split())
            lines.append(
                f"[C{index}] {chunk.title}：{text[:500]}"
            )
        lines.append("以上为原文证据摘录，未使用模型扩写。")
        return "\n".join(lines)

    def synthesize_with_answer(
        self,
        result: RetrievalResult,
        answer: str,
    ) -> dict[str, Any]:
        """以已生成并通过校验的回答构造统一响应（避免二次模型调用）。

        参数说明：
            result: 检索证据。
            answer: Deep Agent 已产出且与证据校验一致的最终回答。
        返回：
            与 synthesize 兼容的响应结构（llm_used=True）。
        """
        return self._response(result, answer, True, "ok")

    def _response(
        self,
        result: RetrievalResult,
        answer: str,
        llm_used: bool,
        llm_status: str,
    ) -> dict[str, Any]:
        """构造统一非流式响应。"""
        return {
            "question": result.question,
            "answer": answer,
            "route": result.route,
            "llm_used": llm_used,
            "llm_status": llm_status,
            "filters": result.filters,
            "reference_cases": [item.to_dict() for item in result.reference_cases],
            "cases": [item.to_dict() for item in result.cases],
            "chunks": [item.to_dict() for item in result.chunks],
            "images": [item.to_dict() for item in result.images],
            "citations": build_citations(result, self.max_context_chunks),
            "warnings": list(result.warnings),
            "counts": result.counts.to_dict() if result.counts else None,
            "delegation_replies": list(result.delegation_replies),
            "matched_cases": list(result.matched_cases),
            "forecast_summary": dict(result.forecast_summary),
            "forecast_tips": list(result.forecast_tips),
        }

    def _no_evidence_response(self, result: RetrievalResult) -> dict[str, Any]:
        """返回明确的无证据结果，禁止模型自由发挥。"""
        return self._response(
            result,
            "没有检索到足以回答该问题的个例或文本证据。",
            False,
            "no_evidence",
        )

    def _chat_available(self) -> bool:
        """安全判断模型是否可用。"""
        try:
            return bool(self.chat and self.chat.is_available())
        except Exception:
            return False

    def _clean_reasoning_artifacts(
        self,
        result: RetrievalResult,
        context: list[str],
        answer: str,
    ) -> str:
        """把混入思考/自我修正痕迹的回答净化为只含最终结论正文。

        策略：
            1) 未检测到思考痕迹时原样返回；
            2) 检测到痕迹时先尝试模型润色（追加润色提示二次生成）；
            3) 润色结果仍含痕迹或调用失败时，确定性提取“最终结论/综上”段；
            4) 均失败则保留原文，并追加 warning 说明。
        参数说明：
            result: 检索证据（warning 追加到 result.warnings）。
            context: 证据上下文块。
            answer: 模型原始回答。
        返回：
            净化后的回答；无法净化时保留原文。
        """
        if not answer or not _contains_reasoning_artifact(answer):
            return answer
        polished = ""
        if self._chat_available():
            try:
                polished = self.chat.answer(
                    question=result.question,
                    system_prompt=_polish_prompt(
                        build_system_prompt(result, self.max_context_chunks)
                    ),
                    context_blocks=context,
                ).strip()
            except Exception:
                polished = ""
        if polished and not _contains_reasoning_artifact(polished):
            return polished
        extracted = _extract_final_conclusion(answer)
        if extracted:
            result.warnings.append("模型回答混入思考过程，已提取最终结论")
            return extracted
        result.warnings.append("模型回答混入思考过程，且无法自动净化，已保留原文")
        return answer

    @staticmethod
    def _stream_done_payload(response: dict[str, Any]) -> dict[str, Any]:
        """流式完成事件不重复发送大段 answer 正文。"""
        return {
            key: value
            for key, value in response.items()
            if key != "answer"
        }
