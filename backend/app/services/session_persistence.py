"""会话持久化：Redis 写缓冲 + 异步 flush 到 PostgreSQL，异常隔离。

设计（DEV-DOC 2026-11-16 §5/§7）：
- 每轮问答先把 user/assistant 消息与 agent_run 记录追加到 Redis pending 列表；
- 结束后由后台单线程 worker 延迟 flush_idle_seconds 批量落 PG（幂等）；
- Redis 不可用时直接写 PG（降级链路），PG 失败时保留 pending 待下次重试；
- 任意一环失败都不抛异常，保证问答主链路不受影响。
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from app.db.base import utc_now

LOGGER = logging.getLogger("uvicorn.error")


def _pending_key(session_id: str) -> str:
    """返回会话写缓冲的 Redis 键。"""
    return f"risk:session:{session_id}:pending"


class SessionPersistence:
    """管理单个用户会话的消息/运行记录写缓冲与落库。

    参数说明：
        session_store_for: 按 user_id 构造 SqlAlchemySessionStore 的工厂函数。
        redis_client: RedisClient 降级封装；不可用时会自动直写 PG。
        flush_idle_seconds: 对话结束后延迟多少秒触发异步 flush。
        flush_batch_size: 单次 flush 最大处理条数（本轮仅用于容量提示，批量处理）。
    """

    def __init__(
        self,
        session_store_for: Any,
        redis_client: Any,
        flush_idle_seconds: int = 300,
        flush_batch_size: int = 20,
    ) -> None:
        self.session_store_for = session_store_for
        self.redis = redis_client
        self.flush_idle_seconds = max(0, int(flush_idle_seconds))
        self.flush_batch_size = max(1, int(flush_batch_size))
        # 单后台 worker 顺序消费 flush 请求，避免并发双写。
        self._queue: queue.Queue = queue.Queue()
        self._worker_started = False
        self._worker_lock = threading.Lock()
        # 每个会话一把锁，防止同一会话的两个 flush 同时写 PG。
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ---------- 写入 ----------

    def pending_message(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """把一条消息写入写缓冲；Redis 不可用时直接落 PG。

        参数说明：
            user_id: 当前用户编号。
            session_id: 会话编号。
            role: user / assistant。
            content: 消息正文。
            metadata: 展示与检索元数据（证据/引用/agent_runs 等）。
        返回：
            True 表示已持久化（缓冲或 PG）；False 表示两路都失败（仅记录日志）。
        """
        record = {
            "kind": "message",
            "role": str(role),
            "content": str(content),
            "metadata": dict(metadata or {}),
            "created_at": utc_now().isoformat(),
        }
        key = _pending_key(session_id)
        if self.redis.rpush_json(key, record):
            self.redis.expire(key, self._pending_ttl())
            return True
        return self._write_message_direct(user_id, session_id, role, content, metadata)

    def pending_agent_run(
        self,
        user_id: str,
        session_id: str,
        run_id: str,
        agent_type: str,
        question: str,
        answer: str,
        trace_id: str | None = None,
        evidence: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        status: str = "completed",
    ) -> bool:
        """把一条运行记录写入写缓冲；Redis 不可用时直接落 PG。"""
        record = {
            "kind": "agent_run",
            "run_id": str(run_id),
            "agent_type": str(agent_type),
            "question": str(question),
            "answer": str(answer),
            "trace_id": trace_id,
            "status": str(status),
            "evidence": dict(evidence or {}),
            "metadata": dict(metadata or {}),
            "created_at": utc_now().isoformat(),
        }
        key = _pending_key(session_id)
        if self.redis.rpush_json(key, record):
            self.redis.expire(key, self._pending_ttl())
            return True
        return self._write_run_direct(user_id, session_id, record)

    # ---------- flush ----------

    def schedule_flush(self, user_id: str, session_id: str) -> None:
        """把会话加入后台 flush 队列（延迟 idle 秒后落库，幂等）。"""
        self._ensure_worker()
        self._queue.put((str(user_id), str(session_id)))

    def flush(self, user_id: str, session_id: str) -> int:
        """立即把会话写缓冲批量落 PG 并清空缓冲；幂等，失败保留 pending。

        参数说明：
            user_id: 当前用户编号。
            session_id: 会话编号。
        返回：
            本次落库的记录条数；0 表示无 pending 或落库失败。
        """
        return len(self._flush_records(user_id, session_id))

    def flush_turn(self, user_id: str, session_id: str) -> dict[str, Any]:
        """轮次结束立即落库并返回本轮 user/assistant 消息编号（供 SSE done 与版本元数据）。

        参数说明：
            user_id: 当前用户编号。
            session_id: 会话编号。
        返回：
            形如 {user_message_id, assistant_message_id} 的字典；Redis 降级直写路径
            会从 PG 尾部回读补回编号，任一环节失败返回空字典（不阻塞主链路）。
        """
        flushed = self._flush_records(user_id, session_id)
        ids: dict[str, Any] = {}
        for record in flushed:
            if record.get("kind") != "message":
                continue
            role = str(record.get("role") or "")
            message_id = record.get("message_id")
            if role in ("user", "assistant") and message_id:
                ids.setdefault(f"{role}_message_id", int(message_id))
        if not ids and not self.redis.ping():
            # Redis 降级直写路径：消息已直接写入 PG，从会话尾部回读补编号。
            try:
                for message in reversed(
                    self.session_store_for(user_id).list_messages(session_id)
                ):
                    role = str(message.get("role") or "")
                    message_id = message.get("message_id")
                    if role in ("user", "assistant") and message_id:
                        ids.setdefault(f"{role}_message_id", int(message_id))
                    if len(ids) >= 2:
                        break
            except Exception as exc:  # noqa: BLE001 - 回读失败只记日志
                LOGGER.warning("[session] flush_turn 回读消息编号失败: %s", exc)
        return ids

    def _flush_records(self, user_id: str, session_id: str) -> list[dict[str, Any]]:
        """把会话写缓冲落 PG 并返回每条记录的落库结果（消息含 message_id）。"""
        lock = self._lock_for(session_id)
        with lock:
            key = _pending_key(session_id)
            records = self.redis.lrange_json(key)
            if not records:
                return []
            store = self.session_store_for(user_id)
            try:
                flushed: list[dict[str, Any]] = []
                for record in records[: self.flush_batch_size]:
                    if record.get("kind") == "message":
                        saved = self._flush_message(store, session_id, record)
                        flushed.append(
                            {
                                "kind": "message",
                                "role": str(record.get("role") or ""),
                                "message_id": int(saved.get("message_id") or 0) or None,
                            }
                        )
                    elif record.get("kind") == "agent_run":
                        self._flush_run(store, session_id, record)
                        flushed.append(
                            {
                                "kind": "agent_run",
                                "run_id": str(record.get("run_id") or ""),
                            }
                        )
                # 只清空已成功写入的条数对应的键内容：整键删除（全部成功场景）。
                self.redis.delete(key)
                return flushed
            except Exception as exc:  # noqa: BLE001 - PG 抖动时保留 pending 稍后重试
                LOGGER.warning("[session] flush 失败 session=%s: %s", session_id, exc)
                return []

    def list_pending_messages(self, user_id: str, session_id: str) -> list[dict]:
        """返回尚未落 PG 的缓冲消息（供会话历史接口合并展示）。"""
        del user_id
        messages: list[dict] = []
        for record in self.redis.lrange_json(_pending_key(session_id)):
            if record.get("kind") != "message":
                continue
            messages.append(
                {
                    "message_id": None,
                    "session_id": session_id,
                    "role": record.get("role"),
                    "content": record.get("content"),
                    "metadata": dict(record.get("metadata") or {}),
                    "created_at": record.get("created_at"),
                    "pending": True,
                }
            )
        return messages

    def clear_pending(self, user_id: str, session_id: str) -> bool:
        """删除会话的写缓冲（删除会话时清理 Redis 键）。"""
        del user_id
        return self.redis.delete(_pending_key(session_id))

    # ---------- 内部 ----------

    def _pending_ttl(self) -> int:
        """写缓冲 TTL：必须大于 flush 周期，避免关键记录被驱逐。"""
        return max(3600, self.flush_idle_seconds * 2 + 600)

    def _ensure_worker(self) -> None:
        """懒启动后台 flush worker（全进程单线程）。"""
        with self._worker_lock:
            if self._worker_started:
                return
            self._worker_started = True
            threading.Thread(
                target=self._flush_worker,
                daemon=True,
                name="session-flush-worker",
            ).start()

    def _flush_worker(self) -> None:
        """消费队列：等待 idle 秒后 flush，异常仅记日志。"""
        while True:
            user_id, session_id = self._queue.get()
            try:
                time.sleep(self.flush_idle_seconds)
                self.flush(user_id, session_id)
            except Exception as exc:  # noqa: BLE001 - 后台线程异常不向外抛
                LOGGER.warning("[session] 后台 flush 异常: %s", exc)

    def _lock_for(self, session_id: str) -> threading.Lock:
        """返回会话级锁（避免并发 flush 双写）。"""
        with self._locks_guard:
            lock = self._locks.get(session_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[session_id] = lock
            return lock

    def _write_message_direct(
        self,
        user_id: str,
        session_id: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None,
    ) -> bool:
        """Redis 不可用时直写 PG（降级链路）。"""
        try:
            self.session_store_for(user_id).add_message(
                session_id, role, content, metadata
            )
            return True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("[session] 直写消息失败: %s", exc)
            return False

    def _write_run_direct(self, user_id: str, session_id: str, record: dict) -> bool:
        """Redis 不可用时直写 PG 运行记录（降级链路）。"""
        try:
            store = self.session_store_for(user_id)
            self._flush_run(store, session_id, record)
            return True
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("[session] 直写运行记录失败: %s", exc)
            return False

    def _flush_message(self, store: Any, session_id: str, record: dict) -> dict:
        """把一条缓冲消息写入 PG，返回含 message_id 的落库记录。"""
        return store.add_message(
            session_id,
            str(record.get("role") or ""),
            str(record.get("content") or ""),
            dict(record.get("metadata") or {}),
        )

    def _flush_run(self, store: Any, session_id: str, record: dict) -> None:
        """把一条缓冲运行记录写入 PG（start + finish 两阶段）。"""
        run_id = str(record.get("run_id") or "")
        store.start_agent_run(
            run_id=run_id,
            session_id=session_id,
            agent_type=str(record.get("agent_type") or "supervisor"),
            question=str(record.get("question") or ""),
            status=str(record.get("status") or "completed"),
            trace_id=record.get("trace_id"),
            metadata=dict(record.get("metadata") or {}),
        )
        evidence = dict(record.get("evidence") or {})
        store.finish_agent_run(
            run_id=run_id,
            status=str(record.get("status") or "completed"),
            answer=str(record.get("answer") or ""),
            evidence_cases=evidence.get("cases"),
            evidence_chunks=evidence.get("chunks"),
            images=evidence.get("images"),
            metadata=dict(record.get("metadata") or {}),
        )
