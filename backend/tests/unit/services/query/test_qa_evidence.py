"""问答证据上下文与引用构造测试：图片上下文、结构化事实注入与 [I] 引用。"""

import dataclasses
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.query.models import (
    CaseEvidence,
    CountEvidence,
    CountGroup,
    ImageEvidence,
    RetrievalResult,
)
from app.services.query.qa_evidence import (
    MAX_CASES_IN_CONTEXT,
    build_citations,
    build_context_blocks,
    build_structured_facts,
    build_system_prompt,
    citations_supported,
)


def _result_with_many_cases(case_count: int) -> RetrievalResult:
    """构造 N 个无日期候选个例（用于验证展示上限与截断提示）。"""
    return RetrievalResult(
        question="山西发生多少次灾害",
        route="structured_cases",
        filters={},
        cases=[
            CaseEvidence(
                case_id=f"c-{index}",
                case_code=f"2025-0{index % 10}-{index:02d}",
                title=f"灾害过程{index}",
                start_date=None,
                end_date=None,
                disasters=("暴雨",),
            )
            for index in range(1, case_count + 1)
        ],
    )


def _result_with_images(case_count: int = 2, image_count: int = 1) -> RetrievalResult:
    """构造带候选个例与图件的检索结果。"""
    cases = [
        CaseEvidence(
            case_id=f"c-{index}",
            case_code=f"2025-07-{index:02d}",
            title=f"7月灾害过程{index}",
            # case_code（2025-07-01）是当月序号，实际发生日期为 07-21/07-22，二者不同
            start_date=date(2025, 7, index + 20),
            end_date=date(2025, 7, index + 20),
            disasters=("暴雨",),
            regions=("晋北",),
        )
        for index in range(1, case_count + 1)
    ]
    images = [
        ImageEvidence(
            image_id=f"img-{index}",
            case_id=f"c-{index}",
            image_type="temperature",
            caption=f"图{index} 山西省最高气温分布",
            object_bucket="case-images",
            object_key=f"{index}.png",
            disasters=("高温",),
            url=f"http://localhost:9000/case-images/{index}.png",
        )
        for index in range(1, image_count + 1)
    ]
    return RetrievalResult(
        question="2025年7月高温过程，请返回相关图片",
        route="hybrid",
        filters={},
        cases=cases,
        images=images,
    )


class TestQaEvidence(unittest.TestCase):
    """证据上下文与引用必须同时覆盖文本、个例与图件。"""

    def test_image_blocks_enter_context(self):
        """图件应以【I】块进入模型上下文，包含图注与访问地址。"""
        result = _result_with_images()
        blocks = build_context_blocks(result, max_context_chunks=6)
        image_blocks = [block for block in blocks if block.startswith("【图件】")]
        self.assertEqual(len(image_blocks), 1)
        self.assertIn("所属个例", image_blocks[0])
        self.assertIn("图1 山西省最高气温分布", image_blocks[0])
        self.assertIn("http://localhost:9000/case-images/1.png", image_blocks[0])

    def test_structured_facts_include_counts(self):
        """确定性计数应作为结构化事实注入系统提示词。"""
        result = dataclasses.replace(
            _result_with_images(case_count=1, image_count=0),
            counts=CountEvidence(
                total=6,
                case_ids=["c-1"],
                groups=[CountGroup(key="7月", count=6, dimension="month")],
            ),
        )

        facts = build_structured_facts(result)

        self.assertIn("共 6 次灾害过程", facts)
        self.assertIn("7月 6次", facts)
        self.assertIn("必须等于该总数", facts)

    def test_citations_include_image_type(self):
        """引用应包含 evidence_type=image 的 I 类引用。"""
        result = _result_with_images()
        citations = build_citations(result, max_context_chunks=6)
        image_citations = [
            item for item in citations if item["evidence_type"] == "image"
        ]
        self.assertEqual(len(image_citations), 1)
        self.assertEqual(image_citations[0]["citation_id"], "I1")
        self.assertEqual(image_citations[0]["image_id"], "img-1")

    def test_citations_supported_accepts_image_citation(self):
        """回答中的 [I1] 引用应通过合法性校验。"""
        result = _result_with_images()
        citations = build_citations(result, max_context_chunks=6)
        self.assertTrue(citations_supported("请参见图件 [I1]。", citations))

    def test_structured_facts_inject_case_count(self):
        """确定性结构化事实应注入命中个例总数，禁止模型自由推断。"""
        result = _result_with_images(case_count=6)
        prompt = build_system_prompt(result, max_context_chunks=6)
        self.assertIn("本次命中 6 个候选个例（详见下方证据块）", prompt)
        self.assertIn("回答中的灾害次数/个例总数必须等于 6", prompt)
        # 修复：不再把 P1~Pn 范围字样暴露给模型，避免模型照抄成无意义列举。
        self.assertNotIn("P1~P6", prompt)
        # 1a 修复：不得再给出"可用引用编号只有 P1、P2…"的枚举示范行。
        self.assertNotIn("可用引用编号只有", prompt)

    def test_system_prompt_forbids_label_enumeration(self):
        """系统提示词必须禁止输出任何引用编号（去编号输出）。"""
        result = _result_with_images(case_count=6)
        prompt = build_system_prompt(result, max_context_chunks=6)
        self.assertIn("禁止出现任何引用编号", prompt)
        self.assertIn("列举多个个例时必须给出个例名称或日期", prompt)

    def test_system_prompt_no_citation_enumeration_line(self):
        """去编号输出：提示词不得出现编号枚举示范，也不得要求模型抄编号。"""
        result = _result_with_images(case_count=6)
        prompt = build_system_prompt(result, max_context_chunks=6)
        self.assertNotIn("可用引用编号只有", prompt)
        self.assertNotIn("P1、P2、P3、P4", prompt)
        self.assertNotIn("引用编号已在各证据块开头标注", prompt)
        self.assertIn("证据块已按类型标注", prompt)
        self.assertIn("禁止出现任何引用编号", prompt)

    def test_context_blocks_hide_case_code_show_title_and_date(self):
        """方案A：上下文块不再暴露 case_code，个例以标题+实际发生日期呈现。"""
        result = _result_with_images(case_count=1, image_count=0)
        blocks = build_context_blocks(result, max_context_chunks=6)
        p_block = next(block for block in blocks if block.startswith("【候选个例】"))
        self.assertNotIn("个例编号", p_block)
        self.assertNotIn("2025-07-01", p_block)
        self.assertIn("标题：7月灾害过程1", p_block)
        self.assertIn("日期：2025-07-21", p_block)

    def test_system_prompt_uses_case_date_field(self):
        """方案A：系统提示词不再解释 case_code，改为要求按“日期”字段列举个例。"""
        result = _result_with_images(case_count=1, image_count=0)
        prompt = build_system_prompt(result, max_context_chunks=6)
        self.assertNotIn("只是个例标识编号，不是发生或记录时间", prompt)
        self.assertIn("实际发生日期以证据块中的“日期”字段为准", prompt)

    def test_structured_facts_empty_without_cases(self):
        """无候选个例时不注入数量事实。"""
        result = _result_with_images(case_count=0)
        self.assertEqual(build_structured_facts(result), "")

    def test_context_blocks_include_all_cases_within_cap(self):
        """命中数不超过上限时全部展示（13 个 -> 13 个 P 块，无截断提示）。"""
        result = _result_with_many_cases(13)
        blocks = build_context_blocks(result, max_context_chunks=6)
        p_blocks = [block for block in blocks if block.startswith("【候选个例】")]
        self.assertEqual(len(p_blocks), 13)
        self.assertFalse(any(block.startswith("【提示】") for block in blocks))

    def test_context_blocks_truncate_above_cap_with_warning(self):
        """命中数超过上限时展示前 N 个并追加截断提示（20 个 -> 15 个 + 提示）。"""
        result = _result_with_many_cases(20)
        blocks = build_context_blocks(result, max_context_chunks=6)
        p_blocks = [block for block in blocks if block.startswith("【候选个例】")]
        self.assertEqual(len(p_blocks), MAX_CASES_IN_CONTEXT)
        hint = next(block for block in blocks if block.startswith("【提示】"))
        self.assertIn("共命中 20 个候选个例", hint)
        self.assertIn("另有 5 个未展示", hint)

    def test_citations_cover_all_displayed_cases(self):
        """引用编号必须与证据块展示数一致，避免 P 编号超出引用范围。"""
        result = _result_with_many_cases(20)
        citations = build_citations(result, max_context_chunks=6)
        p_citations = [
            item for item in citations if item["evidence_type"] == "structured_case"
        ]
        self.assertEqual(len(p_citations), MAX_CASES_IN_CONTEXT)
        ids = {item["citation_id"] for item in p_citations}
        self.assertEqual(ids, {f"P{i}" for i in range(1, MAX_CASES_IN_CONTEXT + 1)})

    def test_structured_facts_aligned_with_displayed_count(self):
        """被截断时结构化事实同时给出总数与展示数，不再与证据块矛盾。"""
        result = _result_with_many_cases(20)
        facts = build_structured_facts(result)
        self.assertIn("本次命中 20 个候选个例", facts)
        self.assertIn("证据块展示前 15 个", facts)
        self.assertIn("另有 5 个未展示", facts)
        self.assertIn("必须等于 20", facts)



    def test_context_blocks_no_citation_numbers(self):
        """去编号输出：证据块前缀不得出现 P/C/R/I 编号标记。"""
        result = _result_with_many_cases(6)
        blocks = build_context_blocks(result, max_context_chunks=6)
        for block in blocks:
            self.assertNotRegex(block, r"【[RPIC]\d+】")
            self.assertNotRegex(block, r"【[RPIC]】")
        self.assertTrue(any(b.startswith("【候选个例】") for b in blocks))

    def test_citations_supported_accepts_answer_without_numbers(self):
        """去编号输出：回答正文无编号时引用校验直接通过。"""
        result = _result_with_images()
        citations = build_citations(result, max_context_chunks=6)
        self.assertTrue(citations_supported("2025年7月21日北部暴雨过程最大降水 303mm。", citations))

    def test_citations_supported_rejects_unknown_number(self):
        """回答仍输出编号时必须都在本次证据范围内，否则判定不合法。"""
        result = _result_with_images(case_count=1, image_count=0)
        citations = build_citations(result, max_context_chunks=6)
        # 只有 P1 在范围内，C1 不在 → 不合法
        self.assertFalse(citations_supported("引用 [C1]。", citations))
        self.assertTrue(citations_supported("引用 [P1]。", citations))

class TestSystemPromptForbidsReasoning(unittest.TestCase):
    """系统提示词必须禁止把思考过程/自我修正写进回答。"""

    def test_system_prompt_forbids_reasoning_process(self):
        """SYSTEM_PROMPT 应包含“只输出结论正文/禁止思考过程”规则。"""
        from app.services.query.qa_evidence import SYSTEM_PROMPT
        self.assertIn("只输出结论正文", SYSTEM_PROMPT)
        self.assertIn("禁止出现思考过程", SYSTEM_PROMPT)
        self.assertIn("不要描述修正过程", SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
