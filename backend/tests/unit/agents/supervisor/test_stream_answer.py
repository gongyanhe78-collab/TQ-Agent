"""Supervisor stream_answer 事件流单元测试。"""

from __future__ import annotations

import unittest
import threading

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


class DeltaSupervisor(SupervisorAgent):
    """在后台 answer 中主动推送回答增量，模拟 Deep 图级流式。"""

    def __init__(self, deltas: list[str], answer: str) -> None:
        """
        参数说明：
            deltas: 模拟模型边生成边推送的文本片段。
            answer: answer() 最终返回的权威回答。
        """
        self.deltas = deltas
        self.answer_text = answer

    def answer(
        self,
        question,
        filters=None,
        top_k=10,
        request_id="",
        on_event=None,
        on_delta=None,
        session_id=None,
        user_id="anonymous",
    ):
        """推送预置增量后返回最终响应。"""
        for delta in self.deltas:
            on_delta(delta)
        return {
            "question": question,
            "answer": self.answer_text,
            "route": "agent_loop",
            "llm_used": True,
            "llm_status": "ok",
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [],
            "slots": {},
            "agent_runs": [],
            "termination_reason": "completed",
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }


class CancelledSupervisor(SupervisorAgent):
    """模拟取消后返回 partial 状态。"""

    def __init__(self):
        """跳过真实依赖初始化，仅测试事件流协议。"""
        self.cancelled = False

    def answer(
        self,
        question,
        filters=None,
        top_k=10,
        request_id="",
        on_event=None,
        on_delta=None,
        session_id=None,
        user_id="anonymous",
        cancel_event=None,
    ):
        """取消事件已设置时返回 cancelled 响应。"""
        self.cancelled = bool(cancel_event and cancel_event.is_set())
        return {
            "question": question,
            "answer": "部分回答",
            "route": "cancelled",
            "llm_used": True,
            "llm_status": "cancelled_by_client",
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": ["客户端已断开"],
            "slots": {"route": "cancelled"},
            "agent_runs": [],
            "termination_reason": "cancelled_by_client",
            "partial": True,
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }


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

    def test_matching_streamed_draft_is_not_replayed(self):
        """图级流式文本与最终 answer 一致时，不得重复切句发送。"""
        fake = DeltaSupervisor(["权威", "回答"], "权威回答")
        events = list(fake.stream_answer("测试问题", top_k=5))

        self.assertNotIn("answer_reset", [event["type"] for event in events])
        deltas = [event["text"] for event in events if event["type"] == "delta"]
        self.assertEqual("".join(deltas), "权威回答")
        self.assertEqual(deltas, ["权威", "回答"])

    def test_mismatched_streamed_draft_is_reset_and_replayed(self):
        """Deep 路径降级后，页面草稿必须清空并重放最终权威回答。"""
        fake = DeltaSupervisor(["不可信", "草稿"], "最终权威回答。")
        events = list(fake.stream_answer("测试问题", top_k=5))
        types = [event["type"] for event in events]

        self.assertIn("answer_reset", types)
        reset_index = types.index("answer_reset")
        replayed = [
            event["text"]
            for event in events[reset_index + 1:]
            if event["type"] == "delta"
        ]
        self.assertEqual("".join(replayed), "最终权威回答。")

    def test_cancel_event_returns_cancelled_done(self):
        """客户端断开后 SSE done 必须标记 cancelled_by_client。"""
        cancel_event = threading.Event()
        cancel_event.set()
        fake = CancelledSupervisor()

        events = list(fake.stream_answer(
            "测试问题",
            cancel_event=cancel_event,
            top_k=5,
        ))

        done = events[-1]
        self.assertEqual(done["type"], "done")
        self.assertEqual(done["termination_reason"], "cancelled_by_client")
        self.assertTrue(done["partial"])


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


class ContextAwareSupervisor(SupervisorAgent):
    """记录后台线程读到的 request_id / 灰度，验证 contextvars 跨线程传播。"""

    def __init__(self) -> None:
        """初始化读取结果容器。"""
        self.seen = {}

    def answer(self, question, filters=None, top_k=10, request_id="", on_event=None, on_delta=None, session_id=None, user_id="anonymous", cancel_event=None):
        """在 worker 线程读取 contextvars 并记录。"""
        from app.core.langfuse import current_request_id
        from app.core.config_ctx import current_model_resolution_for
        self.seen["request_id"] = current_request_id()
        chat = current_model_resolution_for("chat")
        self.seen["chat_model"] = chat.get("model") if chat else None
        return {
            "question": question,
            "answer": "结论",
            "route": "agent_loop",
            "llm_used": True,
            "llm_status": "ok",
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [],
            "slots": {},
            "agent_runs": [],
            "termination_reason": "completed",
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }


class ContextVarPropagationTest(unittest.TestCase):
    """stream_answer 的后台线程应继承主线程的 request_id / 模型灰度（ContextVar）。"""

    def test_worker_thread_inherits_request_context(self) -> None:
        """threading.Thread 通过 copy_context 继承 request_id 与灰度槽位。"""
        from app.core.langfuse import set_request_id
        from app.core.config_ctx import set_model_resolution
        set_request_id("ctx-e2e-001")
        set_model_resolution({
            "chat": {"model": "qwen-gray", "variant": "v1", "config_version": 1, "key": "dashscope_chat_model"},
            "supervisor": {"model": "qwen-super", "variant": "v1", "config_version": 1, "key": "dashscope_supervisor_model"},
        })
        fake = ContextAwareSupervisor()
        events = list(fake.stream_answer("测试问题", top_k=5))
        self.assertGreater(len(events), 0)
        self.assertEqual(fake.seen["request_id"], "ctx-e2e-001")
        self.assertEqual(fake.seen["chat_model"], "qwen-gray")
