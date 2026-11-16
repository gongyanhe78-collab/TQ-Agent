"""Supervisor stream_answer 事件流单元测试。"""

from __future__ import annotations

import unittest

from app.agents.supervisor.agent import _split_answer_sentences
from app.agents.supervisor.agent import SupervisorAgent


class FakeSupervisor(SupervisorAgent):
    """注入固定响应的 Supervisor 桩。"""

    def __init__(self, fixed_response: dict):
        self.fixed_response = fixed_response

    def answer(self, question, filters=None, top_k=10, request_id="", on_event=None, on_delta=None, session_id=None, user_id="anonymous"):
        """返回固定响应（签名对齐 stream_answer 透传的 request_id/on_event/on_delta）。"""
        if on_event is not None:
            # 模拟一条实时执行事件，验证 agent_event 在 retrieval 之前流出。
            on_event({"event_id": "fake-1", "type": "tool", "tool": "pg_find_cases", "status": "completed"})
        return self.fixed_response


class StreamAnswerTest(unittest.TestCase):
    """stream_answer 应产出 retrieval → delta → done 事件序列。"""

    def setUp(self):
        """构造包含证据与回答的固定响应。"""
        self.response = {
            "question": "测试问题",
            "answer": "结论一。结论二！结论三？\n换行后的结论四。",
            "route": "structured_cases",
            "llm_used": True,
            "llm_status": "ok",
            "filters": {},
            "reference_cases": [],
            "cases": [{"case_id": "c1", "title": "个例一"}],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [],
            "slots": {},
            "agent_runs": [],
            "termination_reason": "completed",
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }

    def test_event_sequence(self):
        """事件类型顺序应为 start/agent_event/retrieval/delta/done。"""
        fake = FakeSupervisor(self.response)
        events = list(fake.stream_answer("测试问题", top_k=5))
        self.assertEqual(
            [event["type"] for event in events],
            ["start", "agent_event", "retrieval", "delta", "delta", "delta", "delta", "done"],
        )
        self.assertEqual(events[0]["type"], "start")
        self.assertEqual(events[1]["event"]["event_id"], "fake-1")
        self.assertEqual(events[1]["event"]["type"], "tool")

    def test_retrieval_payload_excludes_answer(self):
        """retrieval 事件应包含证据且不含 answer。"""
        fake = FakeSupervisor(self.response)
        events = list(fake.stream_answer("测试问题", top_k=5))
        # 实时 agent_event 先于 retrieval 流出，按事件类型定位 retrieval。
        retrieval = next(event for event in events if event["type"] == "retrieval")
        self.assertNotIn("answer", retrieval)
        self.assertEqual(retrieval["cases"], [{"case_id": "c1", "title": "个例一"}])

    def test_done_payload_excludes_answer(self):
        """done 事件应包含完整元数据且不含 answer。"""
        fake = FakeSupervisor(self.response)
        events = list(fake.stream_answer("测试问题", top_k=5))
        done = events[-1]
        self.assertNotIn("answer", done)
        self.assertEqual(done["termination_reason"], "completed")

    def test_deltas_join_to_answer(self):
        """所有 delta 拼接应还原完整回答。"""
        fake = FakeSupervisor(self.response)
        events = list(fake.stream_answer("测试问题", top_k=5))
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        self.assertEqual("".join(deltas), self.response["answer"])


class SplitSentencesTest(unittest.TestCase):
    """回答按中文句读切分。"""

    def test_split_sentences(self):
        """句号/感叹号/问号/换行均应切分且保留标点。"""
        text = "第一句。第二句！第三句？\n第四句。"
        parts = _split_answer_sentences(text)
        self.assertEqual(len(parts), 4)
        self.assertTrue(parts[0].endswith("。"))
        self.assertTrue(parts[1].endswith("！"))
        self.assertTrue(parts[2].endswith("？"))

    def test_empty_text(self):
        """空文本返回空列表。"""
        self.assertEqual(_split_answer_sentences(""), [])


if __name__ == "__main__":
    unittest.main()
