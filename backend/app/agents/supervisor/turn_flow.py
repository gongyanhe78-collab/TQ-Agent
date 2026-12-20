"""Supervisor 会话解析、幂等去重、持久化与记忆写入流程（Mixin）。"""

from __future__ import annotations

import logging
from typing import Any

from app.agents.supervisor.compact import _case_ref_dict
from app.observability.context import current_context
from app.observability.metrics import record_route

LOGGER = logging.getLogger("uvicorn.error")


class TurnFlowMixin:
    """会话解析、幂等去重、持久化与记忆写入流程。"""

    def _duplicate_response(
        self,
        question: str,
        cached: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """把幂等命中转换为兼容响应，不执行检索或模型调用。

        参数说明：
            question: 当前重复提交的问题。
            cached: 幂等注册表记录的首次请求信息。
        返回：
            completed 时返回首次响应快照；running/failed 时返回明确状态。
        """
        entry = dict(cached or {})
        status = str(entry.get("status") or "unknown")
        snapshot = entry.get("response")
        if status == "completed" and isinstance(snapshot, dict):
            result = dict(snapshot)
            result["question"] = question
            result["duplicate"] = True
            result["session_id"] = (
                entry.get("session_id") or result.get("session_id") or ""
            )
            result["run_id"] = entry.get("run_id") or result.get("run_id") or ""
            result["termination_reason"] = (
                result.get("termination_reason") or "completed"
            )
            record_route("duplicate")
            return result
        message = (
            "该请求正在处理中，已通过幂等键去重，请稍后查询原会话结果。"
            if status == "running"
            else "该幂等键对应的请求此前未成功完成，请使用新的幂等键重试。"
        )
        result = {
            "question": question,
            "answer": message,
            "route": "duplicate",
            "llm_used": False,
            "llm_status": f"idempotency_{status}",
            "filters": {},
            "reference_cases": [],
            "cases": [],
            "chunks": [],
            "images": [],
            "citations": [],
            "warnings": [message],
            "counts": None,
            "delegation_replies": [],
            "matched_cases": [],
            "forecast_summary": {},
            "forecast_tips": [],
            "session_id": str(entry.get("session_id") or ""),
            "run_id": str(entry.get("run_id") or ""),
            "duplicate": True,
            "termination_reason": f"idempotency_{status}",
            "slots": {"route": "duplicate"},
            "agent_runs": [],
            "budget": {"steps": 0, "model_calls": 0, "tool_calls": 0},
        }
        record_route("duplicate")
        return result

    def _resolve_session(
        self,
        session_id: str | None,
        user_id: str,
        question: str,
    ) -> str:
        """解析/创建会话：校验归属并回填可用 session_id。

        参数说明：
            session_id: 请求携带的会话编号，可能为空。
            user_id: 当前用户编号。
            question: 用户问题（用于自动生成会话标题）。
        返回：
            可用的会话编号；未配置持久化时原样透传请求值。
        """
        if self.session_persistence is None:
            return session_id or ""
        store = self.session_persistence.session_store_for(user_id)
        if session_id:
            try:
                if store.get_session(session_id) is not None:
                    return session_id
            except Exception as exc:  # noqa: BLE001 - 校验失败按新会话处理
                LOGGER.warning("[session] 会话校验失败: %s", exc)
        # 无 session_id 或不属于当前用户：新建会话，标题取问题前 20 字。
        title = (str(question or "").strip()[:20]) or "新会话"
        try:
            created = store.create_session(title=title)
            return str(created.get("session_id") or "")
        except Exception as exc:  # noqa: BLE001 - 建会话失败返回空（不落库）
            LOGGER.warning("[session] 创建会话失败: %s", exc)
            return ""

    def _resolve_regeneration(
        self,
        store: Any,
        session_id: str,
        target_message_id: int,
        instruction: str,
    ) -> dict[str, Any]:
        """解析重新生成的目标回答、原问题与版本组信息。

        参数说明：
            store: 绑定当前用户的会话仓储。
            session_id: 会话编号。
            target_message_id: 目标助手消息编号。
            instruction: 重新生成附加指令（可选）。
        返回：
            {question, source_user_message_id, version_group_id, version,
             regenerated_from_message_id, regeneration_instruction}；
            目标不存在或找不到原问题时抛出 ValueError。
        """
        target = store.get_message(session_id, int(target_message_id))
        if target is None or str(target.get("role") or "") != "assistant":
            raise ValueError("目标助手消息不存在")
        target_metadata = dict(target.get("metadata") or {})
        source_user_message_id = int(
            target_metadata.get("source_user_message_id") or 0
        )
        source_user = (
            store.get_message(session_id, source_user_message_id)
            if source_user_message_id
            else None
        )
        if not source_user or str(source_user.get("role") or "") != "user":
            source_user = store.previous_user_message(
                session_id, int(target_message_id)
            )
        if not source_user:
            raise ValueError("找不到这条回答对应的原问题")
        source_user_message_id = int(source_user.get("message_id") or 0)
        version_group_id = str(
            target_metadata.get("version_group_id")
            or f"user-{source_user_message_id}"
        )
        versions = [
            int((item.get("metadata") or {}).get("version") or 1)
            for item in store.list_messages(session_id)
            if str((item.get("metadata") or {}).get("version_group_id") or "")
            == version_group_id
        ]
        return {
            "question": str(source_user.get("content") or ""),
            "source_user_message_id": source_user_message_id or None,
            "version_group_id": version_group_id,
            "version": max(versions or [1]) + 1,
            "regenerated_from_message_id": int(target_message_id),
            "regeneration_instruction": str(instruction or "").strip(),
        }

    def _persist_turn(
        self,
        session_id: str,
        user_id: str,
        question: str,
        request_id: str,
        response: dict[str, Any],
        *,
        run_id: str,
        status: str,
        user_message_id: int | None = None,
        regeneration_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """把一轮问答的 assistant 消息与 agent_run 落库，并返回本轮消息编号。

        参数说明：
            session_id: 已解析的会话编号。
            user_id: 当前用户编号。
            question: 用户问题（重生成时为原问题）。
            request_id: Langfuse trace 贯穿 ID（写入 agent_runs.trace_id）。
            response: _answer_impl 的完整响应字典。
            run_id: 本轮预先分配的运行编号，供幂等与取消状态复用。
            status: completed / cancelled 等终态。
            user_message_id: 本轮用户消息的 PG 编号（普通问答已直写回）。
            regeneration_meta: 重新生成元数据（非空时写入版本组字段）。
        返回：
            {run_id, user_message_id, assistant_message_id}；任一环节失败时对应
            编号为 None，不抛异常（持久化失败不阻塞回答）。
        """
        metadata: dict[str, Any] = {}
        for key in (
            "citations", "agent_runs", "web_search", "delegation_replies",
            "matched_cases", "forecast_summary", "forecast_tips",
            "route", "llm_status", "termination_reason",
        ):
            value = response.get(key)
            if value:
                metadata[key] = value
        if response.get("partial"):
            metadata["partial"] = True
        # P3：版本组元数据（普通回答 user-{用户消息} 组 version=1；重生成续接原组版本）。
        if regeneration_meta:
            metadata["regenerated_from_message_id"] = regeneration_meta.get(
                "regenerated_from_message_id"
            )
            metadata["regeneration_instruction"] = (
                regeneration_meta.get("regeneration_instruction") or ""
            )
            metadata["source_user_message_id"] = regeneration_meta.get(
                "source_user_message_id"
            )
            metadata["version_group_id"] = (
                regeneration_meta.get("version_group_id") or ""
            )
            metadata["version"] = int(regeneration_meta.get("version") or 1)
        else:
            metadata.update(
                {
                    "regenerated_from_message_id": None,
                    "regeneration_instruction": "",
                    "source_user_message_id": user_message_id,
                    "version_group_id": (
                        f"user-{user_message_id}" if user_message_id else ""
                    ),
                    "version": 1,
                }
            )
        self.session_persistence.pending_message(
            user_id, session_id, "assistant",
            response.get("answer") or "", metadata,
        )
        evidence = {
            "cases": response.get("cases") or [],
            "chunks": response.get("chunks") or [],
            "images": response.get("images") or [],
        }
        self.session_persistence.pending_agent_run(
            user_id=user_id,
            session_id=session_id,
            run_id=run_id,
            agent_type="supervisor",
            question=question,
            answer=response.get("answer") or "",
            # T09：优先使用 Langfuse 真实 Trace ID（根 observation 回写），
            # 未启用埋点时回退到请求贯穿 ID。
            trace_id=current_context().trace_id or request_id or None,
            evidence=evidence,
            metadata=metadata,
            status=status,
        )
        # P3：轮次结束立即落库取回 assistant message_id（SSE done 与消息操作需要），
        # 同时保留后台兜底 flush（flush_turn 失败时稍后重试）。
        ids: dict[str, Any] = {}
        try:
            ids = self.session_persistence.flush_turn(user_id, session_id) or {}
        except Exception as exc:  # noqa: BLE001 - 立即落库失败不阻塞回答
            LOGGER.warning("[session] 轮次立即落库失败: %s", exc)
        self.session_persistence.schedule_flush(user_id, session_id)
        return {
            "run_id": run_id,
            "user_message_id": ids.get("user_message_id") or user_message_id,
            "assistant_message_id": ids.get("assistant_message_id"),
        }

    def _persist_memory(
        self,
        session_id: str,
        user_id: str,
        question: str,
        run_id: str,
        response: dict[str, Any],
        *,
        user_message_id: int | None = None,
        assistant_message_id: int | None = None,
    ) -> None:
        """把本轮问答写入会话短期记忆（case_refs 独立保留，支持跨轮指代）。

        参数说明：
            session_id: 会话编号。
            user_id: 当前用户编号。
            question: 用户问题。
            run_id: 本轮运行记录编号（幂等去重用）。
            response: _answer_impl 的完整响应字典。
            user_message_id: 本轮用户消息编号（重新生成时可回读原问题轮次）。
            assistant_message_id: 本轮助手消息编号（记忆覆盖游标用）。
        """
        turn = {
            "user_message_id": user_message_id or 0,
            "assistant_message_id": assistant_message_id or 0,
            "question": question,
            "answer": response.get("answer") or "",
            "agent_type": "supervisor",
            "intent": response.get("route") or "",
            "retrieval_mode": response.get("route") or "",
            "case_refs": self._extract_memory_case_refs(response),
            "conditions": {},
            "run_id": run_id,
        }
        self.conversation_memory(str(user_id)).refresh(session_id, turn)

    def _ingest_long_term_memory(
        self,
        session_id: str | None,
        user_id: str,
        question: str,
    ) -> None:
        """从用户消息提取长期记忆候选并落 PG（Redis 画像缓存联动失效）。

        LLM 结构化提取启用后，本方法作为 legacy 兼容路径不再同步执行：
        画像改由切会话/空闲定时/兜底扫描时异步调用大模型提取（避免在
        弹窗同时出现"一句话 legacy 候选"与"结构化画像行"两套重复数据）。

        参数说明：
            session_id: 会话编号（为空时跳过）。
            user_id: 当前用户编号。
            question: 用户问题文本。
        """
        if not session_id:
            return
        # 结构化提取启用时，legacy 规则提取让位给异步 LLM 提取（防重复画像行）。
        if bool(getattr(self.settings, "memory_extract_enabled", True)):
            return
        service = self.memory_service(str(user_id))
        candidates = service.extract_candidates(
            user_id=user_id,
            session_id=session_id,
            messages=[{"role": "user", "content": question}],
        )
        if candidates:
            service.ingest_candidates(user_id, candidates)

    def _extract_memory_case_refs(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        """从响应中提取去重后的个例引用（cases 与 matched_cases 合并）。

        参数说明：
            response: _answer_impl 的完整响应字典。
        返回：
            个例引用列表（case_id/title/date_range/disaster_types/…）。
        """
        items: list[Any] = []
        items.extend(response.get("cases") or [])
        items.extend(response.get("matched_cases") or [])
        refs: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            ref = _case_ref_dict(item)
            if ref and ref.get("case_id") not in seen:
                seen.add(ref["case_id"])
                refs.append(ref)
        return refs
