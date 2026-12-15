# -*- coding: utf-8 -*-
"""长期画像 LLM 结构化提取模块单元测试：判定/解析/收敛/去重/预筛/超时降级。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.profile_extractor import (
    ProfileExtractionResult,
    ProfileExtractor,
)


class _FakeChatClient:
    """可编程返回内容的假聊天客户端。"""

    def __init__(self, content: str | None = None, raise_error: bool = False) -> None:
        self.content = content
        self.raise_error = raise_error
        self.calls: list[dict] = []

    def chat(self, messages, temperature=0.1, model=None, **kwargs):
        """记录调用并返回预设内容或抛异常。"""
        self.calls.append({"messages": messages, "model": model})
        if self.raise_error:
            raise RuntimeError("模型不可用")
        return {"content": self.content or "", "tool_calls": []}


def _extractor(content: str | None = None, raise_error: bool = False):
    """构造带假客户端的 ProfileExtractor。"""
    return ProfileExtractor(
        _FakeChatClient(content=content, raise_error=raise_error),
        prompt_registry=None,
        settings=SimpleNamespace(memory_extract_timeout_seconds=30),
    )


class TestProfileExtractorParse(unittest.TestCase):
    """JSON 解析与字段归一。"""

    def test_extracts_structured_fields(self) -> None:
        """含画像信号会话 → 结构化字段解析与 key 收敛。"""
        extractor = _extractor(
            '{"has_profile": true, "extractions": [{"category": "disaster", '
            '"key": "关注灾种", "value": "暴雨、冰雹", "confidence": 0.92, '
            '"summary": "用户希望重点关注暴雨", "quote": "以后重点关注暴雨和冰雹"}]}'
        )
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 1, "content": "以后重点关注暴雨和冰雹"}],
        )
        self.assertTrue(result.has_profile)
        self.assertEqual(len(result.extractions), 1)
        item = result.extractions[0]
        self.assertEqual(item["category"], "disaster")
        self.assertEqual(item["key"], "关注灾种")
        self.assertEqual(item["value"], "暴雨、冰雹")
        self.assertAlmostEqual(item["confidence"], 0.92)
        self.assertFalse(item["custom_key"])

    def test_plain_question_no_profile(self) -> None:
        """普通问答：模型判 has_profile=false → 不产生任何提取。"""
        extractor = _extractor(
            '{"has_profile": false, "extractions": []}'
        )
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 2, "content": "2025年7月山西暴雨最大降水量是多少？"}],
        )
        self.assertFalse(result.has_profile)
        self.assertEqual(result.extractions, [])

    def test_has_profile_true_but_no_items_treated_as_empty(self) -> None:
        """has_profile=true 但 extractions 为空 → 按无画像处理（不写行）。"""
        extractor = _extractor('{"has_profile": true, "extractions": []}')
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 3, "content": "以后帮我留意天气"}],
        )
        self.assertFalse(result.has_profile)

    def test_dedup_same_key_keeps_higher_confidence(self) -> None:
        """同 (category, key) 多条只保留置信度更高的一条。"""
        extractor = _extractor(
            '{"has_profile": true, "extractions": ['
            '{"category": "preference", "key": "回复格式", "value": "用表格", "confidence": 0.7},'
            '{"category": "preference", "key": "回复格式", "value": "用表格和图表", "confidence": 0.95}'
            "]}"
        )
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 4, "content": "以后回复用表格"}],
        )
        self.assertEqual(len(result.extractions), 1)
        self.assertEqual(result.extractions[0]["value"], "用表格和图表")

    def test_custom_key_marked(self) -> None:
        """未收敛到预定义集合的 key 标记 custom_key=true。"""
        extractor = _extractor(
            '{"has_profile": true, "extractions": [{"category": "preference", '
            '"key": "天气偏好", "value": "喜欢看雷达图", "confidence": 0.8}]}'
        )
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 5, "content": "以后给我看雷达图"}],
        )
        self.assertTrue(result.extractions[0]["custom_key"])

    def test_malformed_json_falls_back_empty(self) -> None:
        """模型输出非 JSON → 返回空结果，不抛异常。"""
        extractor = _extractor("抱歉，我无法回答这个问题。")
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 6, "content": "以后重点关注暴雨"}],
        )
        self.assertFalse(result.has_profile)
        self.assertEqual(result.extractions, [])


class TestProfileExtractorPrescreenAndFailure(unittest.TestCase):
    """预筛跳过与失败降级。"""

    def test_prescreen_skips_short_plain_questions(self) -> None:
        """无信号词的短普通问句 → 不调用模型直接返回空。"""
        client = _FakeChatClient("不该被调用")
        extractor = ProfileExtractor(
            client,
            prompt_registry=None,
            settings=SimpleNamespace(memory_extract_timeout_seconds=30),
        )
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 1, "content": "帮我查一下2025年的数据"}],
        )
        self.assertFalse(result.has_profile)
        self.assertEqual(client.calls, [])

    def test_model_failure_returns_empty(self) -> None:
        """模型调用异常 → 返回空结果（任务服务据此不推进游标）。"""
        extractor = _extractor(raise_error=True)
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "user", "message_id": 1, "content": "以后重点关注暴雨"}],
        )
        self.assertFalse(result.has_profile)
        self.assertEqual(result.extractions, [])

    def test_no_user_messages_skips(self) -> None:
        """没有用户消息 → 跳过。"""
        extractor = _extractor("不该被调用")
        result = extractor.extract(
            "u-1", "s-1",
            [{"role": "assistant", "message_id": 1, "content": "好的"}],
        )
        self.assertFalse(result.has_profile)


if __name__ == "__main__":
    unittest.main()
