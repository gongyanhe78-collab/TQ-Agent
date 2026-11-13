"""检索黄金集构建辅助函数测试。"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_retrieval_golden import (  # noqa: E402
    choose_evenly,
    fallback_question,
    parse_question_json,
)


class TestRetrievalGoldenHelpers(unittest.TestCase):
    """黄金集抽样与模型输出解析应可重复。"""

    def test_choose_evenly_keeps_both_ends(self):
        """均匀抽样应覆盖首尾并严格遵守数量上限。"""
        selected = choose_evenly(list(range(10)), 4)

        self.assertEqual(selected, [0, 3, 6, 9])

    def test_parse_question_json_accepts_markdown_fence(self):
        """模型用 Markdown 代码块包裹 JSON 时仍应正常解析。"""
        text = '```json\n[{"source_index": 1, "question": "问题", "answer": "答案"}]\n```'

        parsed = parse_question_json(text)

        self.assertEqual(parsed[0]["answer"], "答案")

    def test_fallback_question_contains_case_and_source_anchor(self):
        """兜底问题必须保留个例定位，不能只有失去上下文的指代。"""
        chunk = {
            "case_title": "7月23-26日北部暴雨过程",
            "title": "7月23-26日北部暴雨过程 -> 环流形势",
            "content": "500hPa高空槽东移，副热带高压外围暖湿气流持续输送。",
        }

        question = fallback_question(chunk)

        self.assertIn(chunk["case_title"], question)
        self.assertIn("环流形势", question)


if __name__ == "__main__":
    unittest.main()
