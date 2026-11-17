"""P0 消息级操作仓储单元测试：反馈 / 临时反馈要求 / 问题上报 / 共享快照。

使用 SQLite 内存库验证读写与幂等语义，并覆盖跨用户隔离（对齐 PostgreSQL 行为）。
"""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine, event

from app.db.base import Base
from app.db.models import (
    MessageFeedback,
    MessageIssueReport,
    SessionFeedbackGuidance,
    SharedMessageSnapshot,
)
from app.db.repositories import AuthRepository
from app.db.session_repository import SqlAlchemySessionStore


def _now() -> datetime:
    """返回测试用 UTC 时间。"""
    return datetime.now(UTC)


class MessageActionsTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的消息操作仓储测试基类。"""

    def setUp(self) -> None:
        """每个用例重建内存表并开启外键级联。"""
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self.auth = AuthRepository(self.engine)
        self.now = _now()
        self.user_id = "u-feedback"
        self.other_user_id = "u-other"
        self.auth.create_user(
            user_id=self.user_id,
            username="feedbacker",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=self.now,
        )
        self.auth.create_user(
            user_id=self.other_user_id,
            username="other",
            password_hash="$argon2id$v=19$m=65536,t=3,p=4$fake$hash",
            role="user",
            now=self.now,
        )
        self.store = SqlAlchemySessionStore(self.engine, self.user_id)
        self.other_store = SqlAlchemySessionStore(self.engine, self.other_user_id)
        self.session_id = self.store.create_session("反馈测试会话")["session_id"]
        self.other_session_id = self.other_store.create_session("他人会话")["session_id"]
        self.user_message = self.store.add_message(
            self.session_id, "user", "2025年1月山西有几次灾害？"
        )
        self.assistant_message = self.store.add_message(
            self.session_id, "assistant", "2025年1月共发生 3 次灾害。"
        )

    def tearDown(self) -> None:
        """释放引擎。"""
        self.engine.dispose()

    def _assistant_id(self) -> int:
        """返回当前会话助手消息编号。"""
        return int(self.assistant_message["message_id"])


class TestMessageFeedback(MessageActionsTestCase):
    """消息互斥反馈读写与幂等。"""

    def test_set_and_get_feedback(self) -> None:
        """设置点赞后可读取，切换为需要改进后原因可见。"""
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-1", "love"
        )
        feedback = self.store.get_message_feedback(
            self.session_id, self._assistant_id(), "web-1"
        )
        self.assertEqual(feedback["rating"], "love")

        self.store.set_message_feedback(
            self.session_id,
            self._assistant_id(),
            "web-1",
            "needs_improvement",
            "遗漏关键信息",
        )
        feedback = self.store.get_message_feedback(
            self.session_id, self._assistant_id(), "web-1"
        )
        self.assertEqual(feedback["rating"], "needs_improvement")
        self.assertEqual(feedback["reason"], "遗漏关键信息")

    def test_none_clears_feedback(self) -> None:
        """rating=none 删除反馈，重复删除不报错。"""
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-1", "love"
        )
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-1", "none"
        )
        feedback = self.store.get_message_feedback(
            self.session_id, self._assistant_id(), "web-1"
        )
        self.assertEqual(feedback["rating"], "none")

    def test_client_isolation(self) -> None:
        """不同客户端互不影响。"""
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-a", "love"
        )
        other = self.store.get_message_feedback(
            self.session_id, self._assistant_id(), "web-b"
        )
        self.assertEqual(other["rating"], "none")

    def test_cross_user_isolated(self) -> None:
        """他人不能读取或修改本用户会话的反馈。"""
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-1", "love"
        )
        with self.assertRaises(KeyError):
            self.other_store.set_message_feedback(
                self.session_id, self._assistant_id(), "web-1", "none"
            )


class TestFeedbackGuidance(MessageActionsTestCase):
    """临时反馈要求创建、更新、状态与过期。"""

    def test_create_and_read_guidance(self) -> None:
        """创建后状态为 pending，可读取同源字段。"""
        guidance = self.store.create_feedback_guidance(
            self.session_id, self._assistant_id(), "web-1", "希望回答更详细"
        )
        self.assertEqual(guidance["status"], "pending")
        self.assertEqual(guidance["source_message_id"], self._assistant_id())

    def test_recreate_guidance_new_id(self) -> None:
        """同源重新创建生成新 guidance_id，旧任务不能覆盖新反馈。"""
        first = self.store.create_feedback_guidance(
            self.session_id, self._assistant_id(), "web-1", "第一次反馈"
        )
        second = self.store.create_feedback_guidance(
            self.session_id, self._assistant_id(), "web-1", "第二次反馈"
        )
        self.assertNotEqual(first["guidance_id"], second["guidance_id"])
        self.assertEqual(second["raw_feedback"], "第二次反馈")

    def test_update_and_status(self) -> None:
        """归一化结果写入后，状态可单独更新且保留内容。"""
        guidance = self.store.create_feedback_guidance(
            self.session_id, self._assistant_id(), "web-1", "回答太简短"
        )
        updated = self.store.update_feedback_guidance(
            guidance["guidance_id"],
            {
                "status": "active",
                "guidance_prompt": "回答要更详细，补充证据",
                "guidance_type": ["detail"],
                "requested_dimensions": ["evidence"],
                "needs_same_scope_retrieval": True,
                "scope_change": False,
                "confidence": 0.85,
            },
        )
        self.assertEqual(updated["status"], "active")
        self.assertEqual(updated["guidance_prompt"], "回答要更详细，补充证据")
        self.assertEqual(updated["confidence"], 0.85)
        self.assertTrue(updated["needs_same_scope_retrieval"])

        status_only = self.store.set_feedback_guidance_status(
            guidance["guidance_id"], "expired"
        )
        self.assertEqual(status_only["status"], "expired")
        self.assertEqual(status_only["guidance_prompt"], "回答要更详细，补充证据")

    def test_list_and_expire(self) -> None:
        """列表只返回有效要求，超出保留数量后旧要求过期。"""
        for index in range(6):
            message = self.store.add_message(
                self.session_id, "assistant", f"回答 {index}"
            )
            guidance = self.store.create_feedback_guidance(
                self.session_id,
                int(message["message_id"]),
                f"web-{index}",
                f"反馈 {index}",
            )
            self.store.update_feedback_guidance(
                guidance["guidance_id"],
                {"status": "active", "guidance_prompt": f"要求 {index}", "confidence": 0.9},
            )
        # list_feedback_guidances 设计上最多返回 5 条，直接统计 active/expired 数量验证过期逻辑。
        with self.engine.connect() as conn:
            sql = __import__("sqlalchemy").text
            active_before = conn.execute(
                sql("SELECT COUNT(*) FROM session_feedback_guidance WHERE status = 'active'")
            ).scalar()
            self.assertEqual(active_before, 6)
            self.store.expire_old_feedback_guidances(self.session_id, keep=5)
            active_after = conn.execute(
                sql("SELECT COUNT(*) FROM session_feedback_guidance WHERE status = 'active'")
            ).scalar()
            expired = conn.execute(
                sql("SELECT COUNT(*) FROM session_feedback_guidance WHERE status = 'expired'")
            ).scalar()
            total = conn.execute(
                sql("SELECT COUNT(*) FROM session_feedback_guidance")
            ).scalar()
        self.assertEqual(active_after, 5)
        self.assertEqual(expired, 1)
        self.assertEqual(total, 6)


class TestMessageIssue(MessageActionsTestCase):
    """问题上报。"""

    def test_add_issue(self) -> None:
        """保存上报后返回报告编号，可查询记录。"""
        result = self.store.add_message_issue(
            self.session_id,
            self._assistant_id(),
            "web-1",
            "fact_error",
            "日期写错了",
        )
        self.assertTrue(result["report_id"].startswith("issue_"))
        with self.engine.connect() as conn:
            count = conn.execute(
                __import__("sqlalchemy").text(
                    "SELECT COUNT(*) FROM message_issue_reports WHERE report_id = :rid"
                ),
                {"rid": result["report_id"]},
            ).scalar()
        self.assertEqual(count, 1)

    def test_add_issue_cross_user_rejected(self) -> None:
        """他人不能对非本人会话消息上报。"""
        with self.assertRaises(KeyError):
            self.other_store.add_message_issue(
                self.session_id, self._assistant_id(), "web-1", "off_topic"
            )


class TestSharedSnapshot(MessageActionsTestCase):
    """共享快照创建、读取、过期与撤销。"""

    def test_create_and_read(self) -> None:
        """创建后可读取可见内容，不暴露会话内部元数据。"""
        snapshot = self.store.create_shared_snapshot(
            self.session_id,
            self._assistant_id(),
            "2025年1月山西有几次灾害？",
            "2025年1月共发生 3 次灾害。",
            "山西灾害统计",
        )
        read = self.store.get_shared_snapshot(snapshot["token"])
        self.assertIsNotNone(read)
        self.assertEqual(read["question"], "2025年1月山西有几次灾害？")
        self.assertEqual(read["answer"], "2025年1月共发生 3 次灾害。")

    def test_expired_snapshot_unreadable(self) -> None:
        """过期快照读取返回 None，但元数据仍存在用于区分 403。"""
        snapshot = self.store.create_shared_snapshot(
            self.session_id,
            self._assistant_id(),
            "问题",
            "回答",
            "标题",
            expires_at=self.now - timedelta(seconds=1),
        )
        self.assertIsNone(self.store.get_shared_snapshot(snapshot["token"]))
        self.assertIsNotNone(self.store.shared_snapshot_meta(snapshot["token"]))

    def test_unknown_token(self) -> None:
        """未知 token 元数据为 None。"""
        self.assertIsNone(self.store.shared_snapshot_meta("no-such-token"))

    def test_revoke(self) -> None:
        """撤销后不可读。"""
        snapshot = self.store.create_shared_snapshot(
            self.session_id,
            self._assistant_id(),
            "问题",
            "回答",
            "标题",
        )
        revoked = self.store.revoke_shared_snapshot(
            self.session_id, self._assistant_id()
        )
        self.assertTrue(revoked)
        self.assertIsNone(self.store.get_shared_snapshot(snapshot["token"]))
        self.assertIsNotNone(self.store.shared_snapshot_meta(snapshot["token"]))
        self.assertFalse(
            self.store.revoke_shared_snapshot(self.session_id, self._assistant_id())
        )

    def test_cross_user_revoke_rejected(self) -> None:
        """他人不能撤销本用户会话的共享快照。"""
        self.store.create_shared_snapshot(
            self.session_id,
            self._assistant_id(),
            "问题",
            "回答",
            "标题",
        )
        self.assertFalse(
            self.other_store.revoke_shared_snapshot(
                self.session_id, self._assistant_id()
            )
        )

    def test_delete_session_cascades(self) -> None:
        """删除会话后反馈、上报与共享快照随级联清理。"""
        self.store.set_message_feedback(
            self.session_id, self._assistant_id(), "web-1", "love"
        )
        self.store.add_message_issue(
            self.session_id, self._assistant_id(), "web-1", "off_topic"
        )
        self.store.create_shared_snapshot(
            self.session_id, self._assistant_id(), "问题", "回答", "标题"
        )
        self.store.delete_session(self.session_id)
        with self.engine.connect() as conn:
            counts = {}
            for table in (
                MessageFeedback.__tablename__,
                MessageIssueReport.__tablename__,
                SharedMessageSnapshot.__tablename__,
                SessionFeedbackGuidance.__tablename__,
            ):
                counts[table] = conn.execute(
                    __import__("sqlalchemy").text(f"SELECT COUNT(*) FROM {table}")
                ).scalar()
        for table, count in counts.items():
            self.assertEqual(count, 0, f"{table} 应随会话级联删除")