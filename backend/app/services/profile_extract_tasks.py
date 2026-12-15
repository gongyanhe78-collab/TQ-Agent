# -*- coding: utf-8 -*-
"""长期画像提取的异步后台任务服务（切会话 / 空闲定时 / 兜底扫描统一入口）。

请求不等待模型调用：schedule 只登记 asyncio.create_task，真正的 LLM 提取在
to_thread 中执行；游标 last_message_id 保证每个会话只处理增量消息，失败时
游标不前移，下次触发自动重试。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.db.base import utc_now

LOGGER = logging.getLogger("uvicorn.error")


class ProfileExtractionTaskService:
    """在应用生命周期内托管画像提取后台任务。

    参数说明：
        repository: MemoryRepository（结构化画像写入与游标读写）。
        extractor: ProfileExtractor（LLM 结构化提取）。
        session_store_for: 按 user_id 构造会话仓储的工厂函数（读消息）。
        memory_service_for: 按 user_id 构造长期记忆服务的工厂函数（写画像）。
        settings: 项目配置（提取开关 / 状态 / 置信度 / 扫描间隔）。
    """

    def __init__(
        self,
        *,
        repository: Any,
        extractor: Any,
        session_store_for: Any,
        memory_service_for: Any,
        settings: Any,
    ) -> None:
        self.repository = repository
        self.extractor = extractor
        self.session_store_for = session_store_for
        self.memory_service_for = memory_service_for
        self.settings = settings
        self.tasks: set[asyncio.Task[None]] = set()
        self._sweep_task: asyncio.Task[None] | None = None

    # ---------- 对外入口 ----------

    def schedule(self, user_id: str, session_id: str) -> dict[str, Any]:
        """登记画像提取任务并立即返回（请求不等待模型调用）。

        参数说明：
            user_id: 会话所属用户编号。
            session_id: 会话编号。
        返回：
            {"ok": bool, "status": 状态文本}；
            disabled=未启用/无模型 key；running=已在提取；scheduled=已登记。
        """
        if not self._enabled():
            return {"ok": False, "status": "disabled"}
        cursor = self.repository.profile_cursor_get(str(session_id))
        if cursor is not None and str(cursor.get("status") or "") == "running":
            return {"ok": True, "status": "running"}
        task = asyncio.create_task(self._run(str(user_id), str(session_id)))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {"ok": True, "status": "scheduled"}

    def start_sweep(self) -> None:
        """启动后端兜底扫描循环（幂等；应用生命周期内只启动一次）。"""
        if self._sweep_task is not None and not self._sweep_task.done():
            return
        self._sweep_task = asyncio.create_task(self._sweep_loop())

    # ---------- 内部实现 ----------

    async def _run(self, user_id: str, session_id: str) -> None:
        """执行一次增量画像提取：读消息 → LLM 提取 → 写结构化画像 → 推进游标。"""
        try:
            store = self.session_store_for(user_id)
            messages = store.list_messages(session_id) or []
            cursor = self.repository.profile_cursor_get(session_id)
            last_id = int((cursor or {}).get("last_message_id") or 0)
            new_messages = [
                message
                for message in messages
                if int(message.get("message_id") or 0) > last_id
            ]
            new_messages.sort(key=lambda item: int(item.get("message_id") or 0))
            if not new_messages:
                self.repository.profile_cursor_update(
                    session_id,
                    user_id,
                    last_message_id=last_id,
                    status="ok",
                    extracted_at=utc_now(),
                )
                return
            max_message_id = max(
                int(message.get("message_id") or 0) for message in new_messages
            )
            # 防重入：先置 running，避免并发触发重复提取同一批消息。
            self.repository.profile_cursor_update(
                session_id,
                user_id,
                last_message_id=last_id,
                status="running",
            )
            result = await asyncio.to_thread(
                self.extractor.extract,
                user_id,
                session_id,
                new_messages,
                model=self._extract_model(),
            )
            if result.has_profile and result.extractions:
                service = self.memory_service_for(user_id)
                service.upsert_profile_extractions(
                    user_id,
                    result.extractions,
                    source_session_id=session_id,
                    source_message_id=max_message_id,
                    default_status=self._default_status(),
                    min_confidence=self._min_confidence(),
                    low_confidence=self._low_confidence(),
                )
            self.repository.profile_cursor_update(
                session_id,
                user_id,
                last_message_id=max_message_id,
                status="ok",
                extracted_at=utc_now(),
            )
        except Exception as exc:  # noqa: BLE001 - 提取失败不影响主链路
            LOGGER.warning(
                "[画像提取] 任务失败 user_id=%s session_id=%s: %s",
                user_id,
                session_id,
                exc,
            )
            try:
                # 失败不推进游标，下次触发自动重试同一批消息。
                self.repository.profile_cursor_update(
                    session_id,
                    user_id,
                    status="failed",
                )
            except Exception:  # noqa: BLE001 - 状态写入失败仅记录
                LOGGER.exception("[画像提取] 失败状态写入异常 session_id=%s", session_id)

    async def _sweep_loop(self) -> None:
        """兜底扫描：周期性调度「有新消息但未提取」的会话。"""
        interval = self._sweep_interval()
        while True:
            await asyncio.sleep(interval)
            try:
                pending = self.repository.pending_extraction_sessions(
                    limit=self._batch_limit()
                )
                for item in pending:
                    self.schedule(
                        str(item.get("user_id") or ""),
                        str(item.get("session_id") or ""),
                    )
            except Exception as exc:  # noqa: BLE001 - 扫描失败仅记录
                LOGGER.warning("[画像提取] 兜底扫描失败: %s", exc)

    # ---------- 配置读取 ----------

    def _enabled(self) -> bool:
        """总开关 + 需要模型 key；未配置 key 时静默禁用。"""
        settings = self.settings
        if settings is None:
            return False
        if not bool(getattr(settings, "memory_extract_enabled", True)):
            return False
        return bool(getattr(settings, "dashscope_api_key", ""))

    def _extract_model(self) -> str | None:
        """提取专用模型；为空返回 None（复用聊天默认模型）。"""
        if self.settings is None:
            return None
        return str(getattr(self.settings, "memory_extract_model", "") or "") or None

    def _default_status(self) -> str:
        """提取成功后的默认状态（active/candidate）。"""
        if self.settings is None:
            return "active"
        return str(getattr(self.settings, "memory_extract_default_status", "active")) or "active"

    def _min_confidence(self) -> float:
        """低于该置信度转 candidate/丢弃。"""
        if self.settings is None:
            return 0.6
        try:
            return float(getattr(self.settings, "memory_extract_min_confidence", 0.6))
        except (TypeError, ValueError):
            return 0.6

    def _low_confidence(self) -> str:
        """低置信度策略：keep（写 candidate）/ discard（丢弃）。"""
        if self.settings is None:
            return "keep"
        return str(getattr(self.settings, "memory_extract_low_confidence", "keep")) or "keep"

    def _sweep_interval(self) -> int:
        """兜底扫描间隔（秒）。"""
        if self.settings is None:
            return 300
        try:
            return max(30, int(getattr(self.settings, "memory_extract_sweep_interval_seconds", 300)))
        except (TypeError, ValueError):
            return 300

    def _batch_limit(self) -> int:
        """单次兜底扫描的会话数上限。"""
        if self.settings is None:
            return 50
        try:
            return max(1, int(getattr(self.settings, "memory_extract_batch_limit", 50)))
        except (TypeError, ValueError):
            return 50

    def close(self) -> None:
        """取消尚未完成的后台任务与扫描循环（应用退出时调用）。"""
        for task in self.tasks:
            task.cancel()
        self.tasks.clear()
        if self._sweep_task is not None:
            self._sweep_task.cancel()
            self._sweep_task = None
        try:
            self.extractor.close()
        except Exception:  # noqa: BLE001 - 关闭失败不影响进程退出
            pass


__all__ = ["ProfileExtractionTaskService"]
