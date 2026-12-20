"""问答编排降级测试。"""

import dataclasses
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.query.models import (
    CaseEvidence,
    ChunkEvidence,
    CountEvidence,
    CountGroup,
    RetrievalResult,
)
from app.services.query.answer_verifier import (
    _contains_reasoning_artifact,
    _extract_final_conclusion,
    verify_answer_against_evidence,
)
from app.services.query.qa import QuestionAnswerAgent


class _UnavailableChat:
    """模拟未配置或不可用的云模型。"""

    def is_available(self):
        return False


class _CaptureChat:
    """记录证据上下文并返回固定回答。"""

    def __init__(self):
        self.context_blocks = []
        self.system_prompt = ""

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.context_blocks = list(kwargs["context_blocks"])
        self.system_prompt = str(kwargs["system_prompt"])
        return "参照个例与候选个例均属于暴雨过程 [R1] [P1]。"


class _RetryChat:
    """首次返回非法引用，第二次在严格提示下返回合法引用。"""

    def __init__(self):
        self.calls = 0
        self.system_prompts = []

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.calls += 1
        self.system_prompts.append(str(kwargs["system_prompt"]))
        if self.calls == 1:
            return "错误引用 [C1]。"
        return "参照个例与候选个例相似 [R1] [P1]。"


class _FakeRetrieval:
    """返回固定证据，隔离外部存储。"""

    def retrieve(self, question, filters=None, top_k=10):
        return RetrievalResult(
            question=question,
            route="hybrid",
            filters={},
            cases=[
                CaseEvidence(
                    case_id="case-1",
                    case_code="2025-07-01",
                    title="7月23-26日北部暴雨过程",
                    start_date=None,
                    end_date=None,
                    disasters=("暴雨",),
                    regions=("晋北",),
                )
            ],
            chunks=[
                ChunkEvidence(
                    chunk_id="chunk-1",
                    case_id="case-1",
                    case_code="2025-07-01",
                    chunk_type="weather_facts",
                    title="7月过程 -> 实况描述",
                    text="过程最大降水量303mm。",
                    score=0.8,
                )
            ],
            images=[],
        )


class _SimilarRetrieval:
    """返回一个参照个例与一个相似候选。"""

    def retrieve(self, question, filters=None, top_k=10):
        return RetrievalResult(
            question=question,
            route="similar_cases",
            filters={},
            reference_cases=[
                CaseEvidence(
                    case_id="case-1",
                    case_code="2025-07-03",
                    title="7月23-26日北部暴雨过程",
                    start_date=None,
                    end_date=None,
                )
            ],
            cases=[
                CaseEvidence(
                    case_id="case-2",
                    case_code="2025-07-01",
                    title="7月1-2日暴雨过程",
                    start_date=None,
                    end_date=None,
                )
            ],
        )


class TestQuestionAnswerFallback(unittest.TestCase):
    """模型不可用时必须返回可追溯证据，而不是编造答案。"""

    def test_fallback_keeps_citation(self):
        """本地兜底回答应包含证据序号+标题和原文，且不出现 [C1] 编号。"""
        agent = QuestionAnswerAgent(_FakeRetrieval(), _UnavailableChat())

        result = agent.answer("2025年7月北部暴雨最大降水量是多少？")

        self.assertFalse(result["llm_used"])
        self.assertIn("1. 7月过程 -> 实况描述", result["answer"])
        self.assertIn("303mm", result["answer"])
        self.assertNotIn("[C1]", result["answer"])
        self.assertEqual(result["chunks"][0]["chunk_id"], "chunk-1")

    def test_similar_context_distinguishes_reference_and_candidates(self):
        """相似问答必须明确标注参照个例，并生成 R 类引用。"""
        chat = _CaptureChat()
        agent = QuestionAnswerAgent(_SimilarRetrieval(), chat)

        result = agent.answer("找几个和2025年7月23-26日北部暴雨相似的个例")

        self.assertTrue(any("相似参照" in item for item in chat.context_blocks))
        self.assertIn("【候选个例】", chat.context_blocks[-1])
        self.assertIn("禁止出现任何引用编号", chat.system_prompt)
        self.assertIn("引用出处一律用个例名称", chat.system_prompt)
        self.assertIn("本次仅为相似个例检索，没有文本块", chat.system_prompt)
        # 去编号输出：系统提示词不再要求抄证据块编号，改为禁止输出编号。
        self.assertNotIn("引用编号已在各证据块开头标注", chat.system_prompt)
        self.assertEqual(result["reference_cases"][0]["case_id"], "case-1")
        citation_ids = [item["citation_id"] for item in result["citations"]]
        self.assertIn("R1", citation_ids)

    def test_invalid_citation_triggers_one_strict_retry(self):
        """模型引用未返回的 C 类证据时应严格重试一次。"""
        chat = _RetryChat()
        agent = QuestionAnswerAgent(_SimilarRetrieval(), chat)

        result = agent.answer("找几个和2025年7月23-26日北部暴雨相似的个例")

        self.assertEqual(chat.calls, 2)
        self.assertIn("上一次回答引用了不存在的证据或缺少依据", chat.system_prompts[1])
        self.assertNotIn("[C1]", result["answer"])
        self.assertEqual(result["llm_status"], "ok")


class _WrongCountChat:
    """始终返回与证据冲突的灾害次数。"""

    def __init__(self):
        self.calls = 0

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.calls += 1
        return "2025年7月共发生 4 次灾害 [P1]。"


class _CorrectCountChat:
    """返回与证据一致的灾害次数。"""

    def __init__(self):
        self.calls = 0

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.calls += 1
        return "2025年7月共发生 6 次灾害 [P1] [P6]。"


def _count_result(case_count: int) -> RetrievalResult:
    """构造 N 个候选个例的检索结果。"""
    return RetrievalResult(
        question="2025年7月发生多少次灾害",
        route="structured_cases",
        filters={},
        cases=[
            CaseEvidence(
                case_id=f"c-{index}",
                case_code=f"2025-07-{index:02d}",
                title=f"7月灾害过程{index}",
                start_date=None,
                end_date=None,
                disasters=("暴雨",),
            )
            for index in range(1, case_count + 1)
        ],
    )


def _count_result_with_counts(total: int, case_count: int) -> RetrievalResult:
    """构造带确定性计数的检索结果（cases 数可少于 total）。"""
    base = _count_result(case_count)
    return dataclasses.replace(
        base,
        counts=CountEvidence(
            total=total,
            case_ids=[f"c-{index}" for index in range(1, case_count + 1)],
            groups=[CountGroup(key="7月", count=total, dimension="month")],
        ),
    )


def _chunk_result(*chunk_texts: str) -> RetrievalResult:
    """构造仅含原文文本块证据的检索结果（无结构化指标）。"""
    return RetrievalResult(
        question="实况细节",
        route="hybrid",
        filters={},
        cases=[],
        chunks=[
            ChunkEvidence(
                chunk_id=f"chunk-{index}",
                case_id=f"c-{index}",
                case_code=f"2025-07-{index:02d}",
                chunk_type="weather_facts",
                title="实况描述",
                text=chunk_text,
                score=0.8,
            )
            for index, chunk_text in enumerate(chunk_texts, start=1)
        ],
    )


class TestVerifyAnswerAgainstEvidence(unittest.TestCase):
    """内容级校验：总量与带单位数值必须与证据一致。"""

    def test_count_mismatch_fails(self):
        """回答“共 4 次”与 6 个命中个例冲突时应校验失败。"""
        result = _count_result(6)
        self.assertFalse(
            verify_answer_against_evidence("2025年7月共发生 4 次灾害", result)
        )

    def test_count_match_passes(self):
        """回答“共 6 次”与 6 个命中个例一致时应校验通过。"""
        result = _count_result(6)
        self.assertTrue(
            verify_answer_against_evidence("2025年7月共发生 6 次灾害", result)
        )

    def test_unsupported_number_fails(self):
        """回答中出现证据里不存在的带单位数值时应校验失败。"""
        result = _metric_result(303.0)
        self.assertFalse(
            verify_answer_against_evidence("最大降水量 999mm [P1]", result)
        )

    def test_supported_number_passes(self):
        """回答中的数值能在指标值中找到时应校验通过。"""
        result = _metric_result(303.0)
        self.assertTrue(
            verify_answer_against_evidence("最大降水量 303mm [P1]", result)
        )

    def test_empty_answer_fails(self):
        """空回答一律视为未通过。"""
        self.assertFalse(verify_answer_against_evidence("", _count_result(1)))

    def test_count_verification_uses_counts_total(self):
        """计数模式以 counts.total 为准，即使 cases 被 Milvus 裁剪。"""
        result = _count_result_with_counts(total=6, case_count=2)

        self.assertTrue(
            verify_answer_against_evidence("2025年7月共发生 6 次灾害", result)
        )
        self.assertFalse(
            verify_answer_against_evidence("2025年7月共发生 4 次灾害", result)
        )

    def test_range_numbers_extract_both_ends(self):
        """“8-10级/50-100mm/0.1~2.5km”应提取区间两端正数，而非 -10/-100 伪影。"""
        from app.services.query.answer_verifier import _measured_numbers

        numbers = _measured_numbers("极大风速8-10级，降水50-100mm，能见度0.1~2.5km")

        self.assertIn(8.0, numbers)
        self.assertIn(10.0, numbers)
        self.assertIn(50.0, numbers)
        self.assertIn(100.0, numbers)
        self.assertIn(0.1, numbers)
        self.assertIn(2.5, numbers)
        self.assertNotIn(-10.0, numbers)
        self.assertNotIn(-100.0, numbers)

    def test_chunk_evidence_supports_answer(self):
        """原文文本块中的站点级数值应能支撑模型回答（解决丢字段误判）。"""
        result = _chunk_result("过程最大降水量303mm，极大风速34.5m/s，达到12级。")

        self.assertTrue(
            verify_answer_against_evidence(
                "最大降水量303mm，极大风速34.5m/s", result
            )
        )

    def test_unsupported_number_with_chunks_still_fails(self):
        """证据块里不存在的数值即使存在其他原文块也应校验失败。"""
        result = _chunk_result("过程最大降水量303mm。")

        self.assertFalse(
            verify_answer_against_evidence(
                "最大降水量999mm，极大风速34.5m/s", result
            )
        )

    def test_comparison_multi_window_counts_pass(self) -> None:
        """比较类答案（1月3次 + 7月6次）且证据含委派回复文本时应校验通过。"""
        result = RetrievalResult(
            question="2025年1月有几次灾害，跟7月的灾害次数有什么不同",
            route="agent_loop",
            filters={},
            cases=[
                CaseEvidence(
                    case_id=f"c1-{index}",
                    case_code=f"2025-01-{index:02d}",
                    title=f"1月灾害过程{index}",
                    start_date=None,
                    end_date=None,
                    disasters=("寒潮",),
                )
                for index in range(1, 4)
            ],
            counts=CountEvidence(total=3, case_ids=[]),
            chunks=[
                ChunkEvidence(
                    chunk_id="delegate:pg_agent:2",
                    case_id="",
                    case_code="",
                    chunk_type="delegate_reply",
                    title="子Agent回复：pg_agent（2025年7月）",
                    text="根据 PostgreSQL 统计结果，2025年7月共发生 **6** 次灾害。",
                    score=1.0,
                )
            ],
        )

        self.assertTrue(
            verify_answer_against_evidence(
                "2025年1月共发生 3 次灾害，7月共发生 6 次灾害，7月是1月的2倍。",
                result,
            )
        )

    def test_comparison_hallucinated_total_fails(self) -> None:
        """比较类答案中出现证据不支撑的总量（如幻觉 8 次）仍应校验失败。"""
        result = RetrievalResult(
            question="2025年1月有几次灾害，跟7月的灾害次数有什么不同",
            route="agent_loop",
            filters={},
            cases=[
                CaseEvidence(
                    case_id=f"c1-{index}",
                    case_code=f"2025-01-{index:02d}",
                    title=f"1月灾害过程{index}",
                    start_date=None,
                    end_date=None,
                    disasters=("寒潮",),
                )
                for index in range(1, 4)
            ],
            counts=CountEvidence(total=3, case_ids=[]),
            chunks=[
                ChunkEvidence(
                    chunk_id="delegate:pg_agent:2",
                    case_id="",
                    case_code="",
                    chunk_type="delegate_reply",
                    title="子Agent回复：pg_agent（2025年7月）",
                    text="根据 PostgreSQL 统计结果，2025年7月共发生 **6** 次灾害。",
                    score=1.0,
                )
            ],
        )

        self.assertFalse(
            verify_answer_against_evidence(
                "2025年1月共发生 3 次灾害，7月共发生 8 次灾害。",
                result,
            )
        )

    def test_gongyou_phrasing_count_matches(self) -> None:
        """“共有 N 次”表述也应参与数量断言（与“共发生 N 次”等价）。"""
        result = _count_result(6)

        self.assertTrue(
            verify_answer_against_evidence("2025年7月共有 6 次灾害", result)
        )
        self.assertFalse(
            verify_answer_against_evidence("2025年7月共有 4 次灾害", result)
        )

    def test_markdown_bold_count_matches(self):
        """“共发生 **6** 次灾害”应通过数量断言。"""
        result = _count_result(6)

        self.assertTrue(
            verify_answer_against_evidence("2025年7月共发生 **6** 次灾害", result)
        )


class TestSynthesizeVerificationGate(unittest.TestCase):
    """synthesize 必须先过内容校验，失败重试后降级为确定性兜底。"""

    def test_wrong_count_retries_then_falls_back(self):
        """模型持续报错次数时，重试一次后降级为模板化统计回答。"""
        chat = _WrongCountChat()
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat)
        result = _count_result(6)

        response = agent.synthesize(result)

        self.assertEqual(chat.calls, 2)
        self.assertEqual(response["llm_status"], "invalid_content")
        self.assertIn("共发生 6 次灾害", response["answer"])
        self.assertTrue(any("内容与证据不一致" in w for w in response["warnings"]))

    def test_correct_count_passes_without_retry(self):
        """模型回答次数正确时不触发重试，保持 ok 状态。"""
        chat = _CorrectCountChat()
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat)
        result = _count_result(6)

        response = agent.synthesize(result)

        self.assertEqual(chat.calls, 1)
        self.assertEqual(response["llm_status"], "ok")
        self.assertIn("共发生 6 次灾害", response["answer"])

    def test_count_fallback_is_deterministic(self):
        """模型不可用时计数类问题直接给出命中个例清单。"""
        agent = QuestionAnswerAgent(_FakeRetrieval(), _UnavailableChat())
        response = agent.synthesize(_count_result(3))
        self.assertFalse(response["llm_used"])
        self.assertIn("共发生 3 次灾害", response["answer"])
        # 1a 修复：兜底清单不再用 [P1]~[Pn] 做列表标记，改为纯序号 + 个例名称。
        self.assertNotIn("[P1]", response["answer"])
        self.assertIn("1. 7月灾害过程1", response["answer"])

    def test_count_fallback_uses_counts_total_and_groups(self):
        """计数兜底以 counts.total 为准，并输出分组统计。"""
        agent = QuestionAnswerAgent(_FakeRetrieval(), _UnavailableChat())
        response = agent.synthesize(_count_result_with_counts(total=6, case_count=2))
        self.assertIn("共发生 6 次灾害", response["answer"])
        self.assertIn("分组统计：7月 6次", response["answer"])

    def test_count_fallback_lists_all_cases_within_cap(self):
        """命中数不超过展示上限时，兜底清单应列出全部个例（13 个全列）。"""
        agent = QuestionAnswerAgent(_FakeRetrieval(), _UnavailableChat())
        response = agent.synthesize(_count_result(13))
        self.assertIn("共发生 13 次灾害", response["answer"])
        self.assertIn("13. 7月灾害过程13", response["answer"])
        # 未超上限：不应出现“另有 N 个未列出”的截断提示。
        self.assertNotIn("未列出", response["answer"])

    def test_count_fallback_truncates_with_note(self):
        """命中数超过展示上限时，兜底清单截断并提示未列出数量。"""
        from app.services.query.qa_evidence import MAX_CASES_IN_CONTEXT
        agent = QuestionAnswerAgent(_FakeRetrieval(), _UnavailableChat())
        response = agent.synthesize(_count_result(20))
        self.assertIn("共发生 20 次灾害", response["answer"])
        hidden = 20 - MAX_CASES_IN_CONTEXT
        self.assertIn(f"另有 {hidden} 个未列出（共 20 个）", response["answer"])


def _metric_result(value: float) -> RetrievalResult:
    """构造带指标值的检索结果。"""
    from app.services.query.models import MetricEvidence

    return RetrievalResult(
        question="最大降水量是多少",
        route="structured_cases",
        filters={},
        cases=[
            CaseEvidence(
                case_id="c-1",
                case_code="2025-07-03",
                title="7月23-26日北部暴雨过程",
                start_date=None,
                end_date=None,
                disasters=("暴雨",),
                metrics=(
                    MetricEvidence(
                        code="precipitation_total_max",
                        name="过程最大降水量",
                        unit="mm",
                        value=value,
                    ),
                ),
            )
        ],
    )


if __name__ == "__main__":
    unittest.main()


class TestVerifyQuestionNumbers(unittest.TestCase):
    """M4：用户问题自带数值应纳入可支撑数值集合。"""

    def test_question_numbers_are_supported(self):
        """回答引用用户问题自带数值（当前事件实况）不应被误杀。"""
        result = dataclasses.replace(
            _metric_result(303.0),
            question="昨日晋东南累计降水120毫米，帮我分析",
        )
        self.assertTrue(
            verify_answer_against_evidence("累计降水量达到120毫米 [P1]", result)
        )

    def test_number_outside_question_and_evidence_still_fails(self):
        """既不在证据也不在问题里的数值仍应校验失败（防幻觉）。"""
        result = _metric_result(303.0)
        self.assertFalse(
            verify_answer_against_evidence("最大降水量 999mm [P1]", result)
        )


class _StreamChat:
    """流式模型桩：is_available + stream_answer 逐段产出固定增量。"""

    def __init__(self, deltas: list[str]):
        self.deltas = deltas
        self.calls = 0

    def is_available(self):
        return True

    def stream_answer(self, question, system_prompt, context_blocks):
        self.calls += 1
        yield from self.deltas


class TestSynthesizeStream(unittest.TestCase):
    """synthesize_stream：增量 yield、响应拼接、无证据兜底与乐观校验。"""

    def _agent(self, chat) -> QuestionAnswerAgent:
        """构造带流式模型桩的 QA Agent（复用固定证据检索）。"""
        return QuestionAnswerAgent(_FakeRetrieval(), chat, max_context_chunks=3)

    def test_streams_deltas_then_response(self):
        """逐段 yield delta，最后一条为完整响应，回答由增量拼接。"""
        chat = _StreamChat(["第一句。", "第二句。"])
        agent = self._agent(chat)
        result = agent.retrieval.retrieve("测试问题")
        items = list(agent.synthesize_stream(result))
        deltas = [item["delta"] for item in items if "delta" in item]
        response = items[-1]["response"]
        self.assertEqual(deltas, ["第一句。", "第二句。"])
        self.assertEqual(response["answer"], "第一句。第二句。")
        self.assertTrue(response["llm_used"])
        self.assertEqual(response["llm_status"], "ok")

    def test_no_evidence_yields_single_fallback_delta(self):
        """无证据时不调用模型，直接 yield 一条兜底 delta + 响应。"""
        chat = _StreamChat(["不应被调用"])
        agent = self._agent(chat)
        result = RetrievalResult(
            question="测试问题", route="hybrid", filters={},
            cases=[], chunks=[], images=[],
        )
        items = list(agent.synthesize_stream(result))
        deltas = [item["delta"] for item in items if "delta" in item]
        self.assertEqual(len(deltas), 1)
        self.assertIn("没有检索到", deltas[0])
        self.assertFalse(items[-1]["response"]["llm_used"])

    def test_invalid_answer_kept_with_warning(self):
        """乐观流式：总量与证据不符时不重试、不删除，仅追加 warning。"""
        # 证据只有 1 个候选个例，回答带合法引用 [P1] 但声称“共 99 次”，
        # 引用校验通过、总量校验失败 → 保留原文并追加证据不一致 warning。
        chat = _StreamChat(["共发生 99 次灾害，参考 [P1]。"])
        agent = self._agent(chat)
        result = agent.retrieval.retrieve("测试问题")
        items = list(agent.synthesize_stream(result))
        response = items[-1]["response"]
        self.assertEqual(response["answer"], "共发生 99 次灾害，参考 [P1]。")
        self.assertIn(
            "与检索证据不一致", "".join(response["warnings"])
        )

class TestReasoningArtifactDetection(unittest.TestCase):
    """思考痕迹检测与最终结论提取（治本 B 层基础能力）。"""

    def test_contradictory_totals_detected(self):
        """同一回答出现两个不同总量（先 6 次又改口 11 次）视为矛盾痕迹。"""
        self.assertTrue(
            _contains_reasoning_artifact("共发生 6 次灾害，重新统计后共发生 11 次灾害。")
        )

    def test_reasoning_markers_detected(self):
        """命中“重新审视/最终结论/让我”等思考标记视为痕迹。"""
        self.assertTrue(
            _contains_reasoning_artifact("等等，让我重新审视。最终结论：共 6 次灾害。")
        )

    def test_clean_answer_not_detected(self):
        """正常结论正文不触发润色。"""
        self.assertFalse(
            _contains_reasoning_artifact("2025年7月共发生 6 次灾害 [P1] [P6]。")
        )

    def test_empty_answer_not_detected(self):
        """空文本不触发润色。"""
        self.assertFalse(_contains_reasoning_artifact(""))

    def test_extract_final_conclusion_from_last_marker(self):
        """从最后一个“最终结论”标记截取结论段。"""
        text = "先写 6 次。重新审视后修正为 11 次。最终结论：共 11 次灾害。"
        self.assertEqual(_extract_final_conclusion(text), "最终结论：共 11 次灾害。")

    def test_extract_falls_back_to_zongshang(self):
        """无“最终结论”时取“综上”段。"""
        text = "先写 6 次。综上，2025年7月共发生 6 次灾害。"
        self.assertEqual(_extract_final_conclusion(text), "综上，2025年7月共发生 6 次灾害。")

    def test_extract_returns_empty_without_marker(self):
        """无任何结论标记时返回空串。"""
        self.assertEqual(_extract_final_conclusion("2025年7月共发生 6 次灾害。"), "")

    def test_gongfasheng_le_count_matches(self):
        """“共发生了 N 次”表述应参与数量断言（修复‘了’字漏匹配）。"""
        result = _count_result(6)
        self.assertTrue(
            verify_answer_against_evidence("2025年7月共发生了 6 次灾害", result)
        )
        self.assertFalse(
            verify_answer_against_evidence("2025年7月共发生了 4 次灾害", result)
        )


class _ReasoningPolishChat:
    """首次回答混入思考痕迹（最终结论正确），润色调用返回干净正文。"""

    def __init__(self):
        self.calls = 0
        self.system_prompts = []

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.calls += 1
        self.system_prompts.append(str(kwargs["system_prompt"]))
        if self.calls == 1:
            return ("先写 6 次？等等，让我重新审视。再次检查后确认："
                    "最终结论：2025年7月共发生 6 次灾害 [P1]。")
        return "2025年7月共发生 6 次灾害 [P1]。"


class _ReasoningStubbornChat:
    """首次与润色调用都混入思考痕迹 → 触发确定性提取最终结论。"""

    def __init__(self):
        self.calls = 0

    def is_available(self):
        return True

    def answer(self, **kwargs):
        self.calls += 1
        return ("共发生 6 次灾害？等等，让我重新审视。修正统计后仍为 6 次。"
                "最终结论：共 6 次灾害 [P1]。")


class TestSynthesizeReasoningPolish(unittest.TestCase):
    """synthesize：回答混入思考痕迹时润色净化或确定性提取。"""

    def test_polishes_reasoning_artifacts_with_second_call(self):
        """二次调用模型润色，输出只含结论正文。"""
        chat = _ReasoningPolishChat()
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat)
        result = _count_result(6)

        response = agent.synthesize(result)

        self.assertEqual(chat.calls, 2)
        self.assertEqual(response["answer"], "2025年7月共发生 6 次灾害 [P1]。")
        self.assertEqual(response["llm_status"], "ok")
        # 润色提示已追加“混入了思考过程”指令。
        self.assertIn("混入了思考过程", chat.system_prompts[1])

    def test_extracts_final_conclusion_when_polish_still_has_artifacts(self):
        """润色仍混入思考痕迹时，确定性提取最终结论并追加 warning。"""
        chat = _ReasoningStubbornChat()
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat)
        result = _count_result(6)

        response = agent.synthesize(result)

        self.assertEqual(chat.calls, 2)
        self.assertEqual(response["answer"], "最终结论：共 6 次灾害 [P1]。")
        self.assertTrue(any("已提取最终结论" in w for w in response["warnings"]))
        self.assertEqual(response["llm_status"], "ok")

    def test_clean_answer_not_touched(self):
        """无思考痕迹的回答不触发二次调用。"""
        chat = _CorrectCountChat()
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat)
        result = _count_result(6)

        response = agent.synthesize(result)

        self.assertEqual(chat.calls, 1)
        self.assertIn("共发生 6 次灾害", response["answer"])


class TestSynthesizeStreamReasoningPolish(unittest.TestCase):
    """synthesize_stream：流式草稿混入思考痕迹时，最终 answer 被净化。"""

    def test_stream_polish_extracts_final_conclusion(self):
        """流式完成后确定性提取最终结论，只替换 response.answer。"""
        chat = _StreamChat(
            ["共发生 6 次灾害？等等，让我重新审视。最终结论：共 6 次灾害 [P1]。"]
        )
        agent = QuestionAnswerAgent(_FakeRetrieval(), chat, max_context_chunks=3)
        result = _count_result(6)

        items = list(agent.synthesize_stream(result))
        deltas = [item["delta"] for item in items if "delta" in item]
        response = items[-1]["response"]

        # 流式增量保持原文（思考痕迹仍会被 supervisor 对账重放覆盖），
        # 但最终 response.answer 必须是净化后的结论正文。
        self.assertIn("等等", deltas[0])
        self.assertEqual(response["answer"], "最终结论：共 6 次灾害 [P1]。")
        self.assertTrue(any("已提取最终结论" in w for w in response["warnings"]))
