"""运行期评测器引用校验测试。"""

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_runtime import _citation_supported  # noqa: E402


class TestCitationSupport(unittest.TestCase):
    """只有回答引用真实返回的证据编号才算支持。"""

    def test_accepts_returned_citation(self):
        """命中 R/P/C 引用且证据存在时应通过。"""
        self.assertTrue(
            _citation_supported(
                "参照过程为暴雨 [R1]，候选为同类过程 [P1]。",
                [{"citation_id": "R1"}, {"citation_id": "P1"}],
            )
        )

    def test_accepts_chinese_bracket_citation(self):
        """模型使用中文方括号时仍应按同一证据编号识别。"""
        self.assertTrue(
            _citation_supported(
                "候选个例为【P1】，参照个例为【R1】。",
                [{"citation_id": "R1"}, {"citation_id": "P1"}],
            )
        )

    def test_rejects_unknown_or_missing_citation(self):
        """未知引用或没有引用时不得计为支持。"""
        citations = [{"citation_id": "P1"}]
        self.assertFalse(_citation_supported("依据 [P9]。", citations))
        self.assertFalse(_citation_supported("没有引用。", citations))


if __name__ == "__main__":
    unittest.main()
