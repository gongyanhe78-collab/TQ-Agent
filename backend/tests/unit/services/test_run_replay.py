"""失败运行重放服务测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.query.run_replay import list_failed_runs, replay_failed_run


class _Store:
    """最小用户会话仓储替身。"""

    def __init__(self) -> None:
        self.sessions = [{"session_id": "s1"}]
        self.runs = {
            "r1": {
                "run_id": "r1",
                "session_id": "s1",
                "question": "失败问题",
                "status": "failed",
                "created_at": "2026-11-16T10:00:00+00:00",
            }
        }

    def list_sessions(self):
        return list(self.sessions)

    def list_agent_runs(self, session_id):
        return [run for run in self.runs.values() if run["session_id"] == session_id]

    def get_agent_run_by_id(self, run_id):
        return self.runs.get(run_id)

    def get_session(self, session_id):
        return {"session_id": session_id}


class _Supervisor:
    """记录重放调用参数。"""

    def __init__(self) -> None:
        self.calls = []

    def answer(self, question, **kwargs):
        self.calls.append({"question": question, **kwargs})
        return {"answer": "重放成功", "termination_reason": "completed"}


class RunReplayTest(unittest.TestCase):
    """重放必须复用原会话且只处理 failed 运行。"""

    def test_list_and_replay_failed_run_reuses_session(self) -> None:
        """失败运行应被列出并在原 session_id 上重放。"""
        store = _Store()
        supervisor = _Supervisor()

        runs = list_failed_runs(store)
        result = replay_failed_run(store, supervisor, "r1", user_id="u1")

        self.assertEqual([run["run_id"] for run in runs], ["r1"])
        self.assertEqual(result["status"], "completed")
        self.assertEqual(supervisor.calls[0]["session_id"], "s1")
        self.assertEqual(supervisor.calls[0]["idempotency_key"], "replay:r1")

    def test_non_failed_run_is_skipped(self) -> None:
        """completed/running 运行不得被重放。"""
        store = _Store()
        store.runs["r1"]["status"] = "completed"
        result = replay_failed_run(store, _Supervisor(), "r1", user_id="u1")
        self.assertTrue(result["skipped"])


if __name__ == "__main__":
    unittest.main()
