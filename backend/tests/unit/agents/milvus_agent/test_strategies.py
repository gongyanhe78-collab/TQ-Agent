"""Milvus 子 Agent 策略单元测试：查询文本重写。"""

from __future__ import annotations

import unittest

from app.agents.milvus_agent.strategies import rewrite_query_text


class TestRewriteQueryText(unittest.TestCase):
    """查询文本重写规则。"""

    def test_no_rewrite_when_hit(self) -> None:
        """已有命中时不改写查询文本。"""
        rewritten = rewrite_query_text(
            "最大值出现在哪个站",
            {"chunks": [{"chunk_id": "c1"}]},
        )
        self.assertIsNone(rewritten)

    def test_rewrite_adds_disaster(self) -> None:
        """无命中时补灾种词增强 BM25。"""
        rewritten = rewrite_query_text(
            "2025年7月温度最高多少",
            {"chunks": []},
        )
        self.assertIsNotNone(rewritten)
        self.assertIn("高温", rewritten)


if __name__ == "__main__":
    unittest.main()
