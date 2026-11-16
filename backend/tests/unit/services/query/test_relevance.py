"""知识库相关性判定模块单元测试：规则层 + LLM 兜底。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.services.query.relevance import classify_kb_relevance


class _FakeChat:
    """模拟聊天客户端：可配置返回 JSON、不可用或抛异常。"""

    def __init__(self, payload: str | None = None, available: bool = True, exc: Exception | None = None):
        self.payload = payload
        self.available = available
        self.exc = exc
        self.calls: list[dict] = []

    def is_available(self) -> bool:
        return self.available

    def chat(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        if self.exc:
            raise self.exc
        return {"content": self.payload, "tool_calls": []}


class TestRuleLayer(unittest.TestCase):
    """规则层：领域特征词命中相关、明确库外信号命中无关。"""

    def test_shanxi_statistics_related(self) -> None:
        d = classify_kb_relevance("2025年山西7月发生几次暴雨？")
        self.assertEqual(d.verdict, "related")
        self.assertEqual(d.source, "rule")

    def test_shanxi_city_related(self) -> None:
        d = classify_kb_relevance("昨天晋城下的雨有多大？")
        self.assertEqual(d.verdict, "related")

    def test_disaster_type_related(self) -> None:
        d = classify_kb_relevance("什么是寒潮？")
        self.assertEqual(d.verdict, "related")

    def test_similar_case_signal_related(self) -> None:
        d = classify_kb_relevance("晋东南出现极端暖区暴雨，帮我分析一下并作出预警")
        self.assertEqual(d.verdict, "related")

    def test_multi_target_compare_related(self) -> None:
        d = classify_kb_relevance("1月与7月灾害次数有什么不同")
        self.assertEqual(d.verdict, "related")

    def test_other_city_weather_unrelated(self) -> None:
        d = classify_kb_relevance("今天重庆天气怎么样？")
        self.assertEqual(d.verdict, "unrelated")
        self.assertEqual(d.source, "rule")

    def test_offtopic_unrelated(self) -> None:
        d = classify_kb_relevance("股票今天涨了吗")
        self.assertEqual(d.verdict, "unrelated")

    def test_other_city_rain_unrelated(self) -> None:
        d = classify_kb_relevance("北京明天会下雨吗")
        self.assertEqual(d.verdict, "unrelated")

    def test_empty_question_conservative(self) -> None:
        d = classify_kb_relevance("")
        self.assertEqual(d.verdict, "related")

    def test_uncertain_without_chat_conservative(self) -> None:
        # 无客户端：规则未决时保守放行知识库。
        d = classify_kb_relevance("台风是怎么形成的？")
        self.assertEqual(d.verdict, "related")
        self.assertEqual(d.source, "rule_fallback")


class TestLLMLayer(unittest.TestCase):
    """LLM 兜底：仅 uncertain 才调用，失败/低置信保守放行。"""

    def test_llm_unrelated_high_confidence(self) -> None:
        chat = _FakeChat(
            payload='{"relevant": false, "confidence": 0.85, "reason": "通用气象常识"}'
        )
        d = classify_kb_relevance("台风是怎么形成的？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "unrelated")
        self.assertEqual(d.source, "llm")
        self.assertEqual(len(chat.calls), 1)

    def test_rule_hit_skips_llm(self) -> None:
        # 规则已命中相关时不应再调 LLM。
        chat = _FakeChat(payload='{"relevant": true, "confidence": 0.99, "reason": "库内统计"}')
        d = classify_kb_relevance("2025年山西7月发生几次暴雨？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "related")
        self.assertEqual(len(chat.calls), 0)

    def test_llm_unrelated_low_confidence_conservative(self) -> None:
        # 规则未决问题 + LLM 无关但低置信 → 保守放行知识库。
        chat = _FakeChat(payload='{"relevant": false, "confidence": 0.5, "reason": "不确定"}')
        d = classify_kb_relevance("台风是怎么形成的？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "related")
        self.assertEqual(d.source, "rule_fallback")

    def test_when_weather_rule_unrelated_without_llm(self) -> None:
        # 时间性天气问句由规则层直接判无关，不经过 LLM。
        chat = _FakeChat(payload='{"relevant": false, "confidence": 0.5, "reason": "不应被调用"}')
        d = classify_kb_relevance("明天会下雨吗", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "unrelated")
        self.assertEqual(len(chat.calls), 0)

    def test_llm_failure_conservative(self) -> None:
        chat = _FakeChat(exc=RuntimeError("boom"))
        d = classify_kb_relevance("台风是怎么形成的？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "related")

    def test_llm_unavailable_conservative(self) -> None:
        chat = _FakeChat(available=False)
        d = classify_kb_relevance("台风是怎么形成的？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "related")
        self.assertEqual(len(chat.calls), 0)

    def test_llm_bad_json_conservative(self) -> None:
        chat = _FakeChat(payload="不是 JSON")
        d = classify_kb_relevance("台风是怎么形成的？", chat=chat, supervisor_model="m")
        self.assertEqual(d.verdict, "related")


if __name__ == "__main__":
    unittest.main()
