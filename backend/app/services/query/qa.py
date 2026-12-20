"""证据约束的问答编排：检索、提示词构造、模型调用与本地降级。

QuestionAnswerAgent.synthesize() 公开给定 RetrievalResult 的合成能力，
供 Supervisor 主 Agent 在 agent 循环产出证据后复用（不重复走检索）。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from app.services.query.intent import is_count_question

from .answer_verifier import (
    _contains_reasoning_artifact,
    _extract_final_conclusion,
    _polish_prompt,
    verify_answer_against_evidence,
)
from .models import RetrievalResult
from .qa_evidence import (
    MAX_CASES_IN_CONTEXT,
    build_citations,
    build_context_blocks,
    build_system_prompt,
    citations_supported,
    metric_summary,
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
                # 1a 修复：兜底清单不用 [P1]~[Pn] 做列表标记，改为纯序号 + 个例名称/日期，
                # 用户最终输出不再出现 P/C 编号。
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
                        f"{index}. {case.title}：{metric_text or '暂无结构化指标'}"
                    )
            if result.cases:
                lines.append("已检索到以下候选个例：")
                for index, case in enumerate(result.cases[:5], start=1):
                    metric_text = metric_summary(case)
                    lines.append(
                        f"{index}. {case.title}：{metric_text or '暂无结构化指标摘录'}"
                    )
            if lines:
                lines.append("以上为 PostgreSQL 结构化事实摘录，未使用模型扩写。")
                return "\n".join(lines)
            return "没有检索到足以回答该问题的证据。"

        lines = ["已检索到以下相关证据："]
        for index, chunk in enumerate(result.chunks[: self.max_context_chunks], start=1):
            text = " ".join(chunk.text.split())
            lines.append(
                f"{index}. {chunk.title}：{text[:500]}"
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
