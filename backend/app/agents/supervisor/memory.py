"""会话内短期记忆：分层压缩 + Redis 热存 + PG 权威回源（移植自 evaluation-optimization）。

设计（DEV-DOC 2026-11-16 §8）：
- 三层结构：previous_turn（最近一轮完整）/ medium_turns（往前 4 轮中粒度）/
  long_term_summary（更早轮次渐进压缩 ≤2200 字）；
- case_refs 独立于正文去重保留（≤40），保证「这8次」这类跨轮指代永远可找回；
- 状态读写：Redis（risk:session:{session_id}:memory，TTL 24h）优先，PG
  session_agent_states(agent_type=conversation_memory) 权威回源；
- 每轮回答结束后由 Supervisor 调用 refresh() 写入结构化轮次摘要，下一轮
  build_context() 直接读取，不依赖消息异步落库的时序。
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any

MEMORY_AGENT_TYPE = "conversation_memory"
_MEMORY_REDIS_KEY = "risk:session:{session_id}:memory"
_MEMORY_REDIS_TTL = 24 * 3600


class ConversationMemoryManager:
    """从结构化轮次生成可控长度的分层记忆，并按 session_id 持久化。

    参数说明：
        session_store: 绑定当前用户的 SqlAlchemySessionStore（PG 权威状态）。
        redis_client: 可选 RedisClient；为空或不可用时直接走 PG。
        token_budget: 历史上下文 token 预算。
        reserve_ratio: 为当前问题与模型输出预留的比例（默认 0.30）。
        recent_turn_limit: 保留的最近轮次上限。
        case_provider: 可选标准个例目录提供方，用于校验/刷新 case_refs。
    """

    def __init__(
        self,
        session_store: Any,
        *,
        redis_client: Any | None = None,
        token_budget: int = 6000,
        reserve_ratio: float = 0.30,
        recent_turn_limit: int = 6,
        case_provider: Callable[[], list[Any]] | None = None,
    ) -> None:
        self.session_store = session_store
        self.redis = redis_client
        self.token_budget = max(1200, int(token_budget))
        self.reserve_ratio = min(0.6, max(0.1, float(reserve_ratio)))
        self.recent_turn_limit = max(2, int(recent_turn_limit))
        self.case_provider = case_provider

    # ---------- 对外入口 ----------

    def build_context(self, session_id: str) -> dict[str, Any]:
        """读取当前会话记忆并返回注入包（无会话时返回结构稳定的空包）。"""
        if not session_id:
            return self._empty_packet("")
        state = self._get_state(session_id)
        self._validate_state_case_refs(state, self._catalog()[0])
        self._compress_state(state)
        packet = self._packet(session_id, state)
        self._save_state(session_id, state)
        return packet

    def load_context(self, session_id: str) -> dict[str, Any]:
        """build_context 的别名：读路径统一走 Redis 优先、PG 回源。"""
        return self.build_context(session_id)

    def context_before_message(self, session_id: str, message_id: int) -> dict[str, Any]:
        """读取指定消息之前的会话记忆（重新生成时排除旧回答及其后内容）。

        参数说明：
            session_id: 会话编号。
            message_id: 目标助手消息编号；只保留严格早于该消息的轮次。
        返回：
            与 build_context 同结构的记忆注入包；不写回状态（只读视图）。
        """
        if not session_id:
            return self._empty_packet("")
        state = dict(self._get_state(session_id) or {})
        state["recent_turns"] = [
            turn
            for turn in (state.get("recent_turns") or [])
            if isinstance(turn, dict)
            and int(turn.get("assistant_message_id") or 0) > 0
            and int(turn.get("assistant_message_id") or 0) < int(message_id)
        ]
        self._validate_state_case_refs(state, self._catalog()[0])
        return self._packet(session_id, state)

    def refresh(self, session_id: str, turn: dict[str, Any]) -> dict[str, Any]:
        """把一轮已完成的问答写入记忆并压缩（按 run_id 幂等，可重复调用）。

        参数说明：
            session_id: 会话编号。
            turn: 结构化轮次（question/answer/agent_type/intent/retrieval_mode/
                  case_refs/conditions/run_id）。
        返回：
            更新后的记忆注入包。
        """
        if not session_id:
            return self._empty_packet("")
        state = self._get_state(session_id)
        turns = list(state.get("recent_turns") or [])
        digest = self._digest_from_turn(turn)
        run_id = str(digest.get("run_id") or "")
        if turns and str(turns[-1].get("run_id") or "") == run_id:
            turns[-1] = digest
        else:
            turns.append(digest)
        state["recent_turns"] = turns
        state["covered_message_id"] = int(
            turn.get("assistant_message_id")
            or int(state.get("covered_message_id") or 0) + 1
        )
        self._validate_state_case_refs(state, self._catalog()[0])
        self._compress_state(state)
        packet = self._packet(session_id, state)
        state["estimated_context_tokens"] = packet["budget"]["estimated_tokens"]
        self._save_state(session_id, state)
        return packet

    # ---------- 状态存取（Redis 热 + PG 权威） ----------

    def _get_state(self, session_id: str) -> dict[str, Any]:
        """读记忆状态：Redis 命中直接返回；miss 回源 PG 并回填 Redis。"""
        if self.redis is not None:
            cached = self.redis.get_json(_MEMORY_REDIS_KEY.format(session_id=session_id))
            if isinstance(cached, dict):
                self.redis.expire(_MEMORY_REDIS_KEY.format(session_id=session_id), _MEMORY_REDIS_TTL)
                return cached
        state = self.session_store.get_agent_state(session_id, MEMORY_AGENT_TYPE) or self._new_state()
        self._write_redis(session_id, state)
        return state

    def _save_state(self, session_id: str, state: dict[str, Any]) -> None:
        """写记忆状态：Redis（若可用）+ PG 权威（压缩边界同步写，异常隔离）。"""
        self._write_redis(session_id, state)
        try:
            self.session_store.save_agent_state(session_id, MEMORY_AGENT_TYPE, state)
        except Exception as exc:  # noqa: BLE001 - PG 抖动不阻塞主链路
            LOGGER.warning("[memory] 保存会话记忆失败: %s", exc)

    def _write_redis(self, session_id: str, state: dict[str, Any]) -> None:
        """把记忆状态写入 Redis 并滑动续期 TTL（失败静默）。"""
        if self.redis is None:
            return
        key = _MEMORY_REDIS_KEY.format(session_id=session_id)
        if self.redis.set_json(key, state, ttl_seconds=_MEMORY_REDIS_TTL):
            self.redis.expire(key, _MEMORY_REDIS_TTL)

    # ---------- 轮次摘要与压缩 ----------

    def _digest_from_turn(self, turn: dict[str, Any]) -> dict[str, Any]:
        """把结构化轮次转成记忆摘要（压缩正文，独立保留 case_refs）。"""
        case_refs = self._case_refs(turn.get("case_refs") or [])
        agent_type = str(turn.get("agent_type") or "")
        intent = str(turn.get("intent") or "")
        if not intent:
            intent = self._intent_from_agent(agent_type, turn)
        return {
            "user_message_id": int(turn.get("user_message_id") or 0),
            "assistant_message_id": int(turn.get("assistant_message_id") or 0),
            "question": self._compact_text(str(turn.get("question") or ""), 800),
            "answer_summary": self._compact_text(str(turn.get("answer") or ""), 700),
            "agent_type": agent_type,
            "intent": intent,
            "retrieval_mode": str(turn.get("retrieval_mode") or ""),
            "case_refs": case_refs,
            "conditions": dict(turn.get("conditions") or {}),
            "run_id": str(turn.get("run_id") or ""),
            "reference_type": "none",
        }

    def _compress_state(self, state: dict[str, Any]) -> None:
        """旧轮次逐步并入长期摘要，始终为当前问题和模型输出预留 30% 空间。"""
        recent_turns = list(state.get("recent_turns") or [])
        while len(recent_turns) > self.recent_turn_limit:
            self._merge_long_term(state, recent_turns.pop(0))
        state["recent_turns"] = recent_turns

        history_budget = int(self.token_budget * (1.0 - self.reserve_ratio))
        while len(recent_turns) > 1 and self._estimate_tokens(self._packet("", state)) > history_budget:
            self._merge_long_term(state, recent_turns.pop(0))
            state["recent_turns"] = recent_turns

        if self._estimate_tokens(self._packet("", state)) > history_budget and recent_turns:
            recent_turns[-1]["answer_summary"] = self._compact_text(
                recent_turns[-1].get("answer_summary", ""), 360
            )
        state["recent_turns"] = recent_turns

    def _merge_long_term(self, state: dict[str, Any], turn: dict[str, Any]) -> None:
        """将较早轮次压缩为主题摘要，同时单独保存不可丢失的个例标识。"""
        case_titles = "、".join(
            item.get("title") or item.get("case_id") or ""
            for item in turn.get("case_refs") or []
        )
        line = (
            f"问题：{self._compact_text(turn.get('question', ''), 120)}；"
            f"结论：{self._compact_text(turn.get('answer_summary', ''), 180)}"
        )
        if case_titles:
            line += f"；涉及个例：{self._compact_text(case_titles, 180)}"
        reference_type = str(turn.get("reference_type") or "none")
        if reference_type != "none":
            line += f"；实体来源：{reference_type}"
            state["long_term_reference_types"] = list(dict.fromkeys([
                *(state.get("long_term_reference_types") or []),
                reference_type,
            ]))
        existing = str(state.get("long_term_summary") or "")
        combined = "\n".join(item for item in (existing, line) if item)
        state["long_term_summary"] = self._progressive_compact(combined, 2200)
        state["long_term_case_refs"] = self._case_refs(
            [*(state.get("long_term_case_refs") or []), *(turn.get("case_refs") or [])],
            limit=40,
        )

    def _packet(self, session_id: str, state: dict[str, Any]) -> dict[str, Any]:
        """构建「长期摘要 + 较近轮次 + 上一轮详细摘要」的模型输入包。"""
        turns = list(state.get("recent_turns") or [])
        previous_turn = dict(turns[-1]) if turns else {}
        medium_turns = [self._medium_turn(turn) for turn in turns[:-1][-4:]]
        available_refs = self._case_refs(
            [
                *(previous_turn.get("case_refs") or []),
                *(item for turn in reversed(medium_turns) for item in (turn.get("case_refs") or [])),
                *(state.get("long_term_case_refs") or []),
            ],
            limit=40,
        )
        packet = {
            "version": 2,
            "session_id": session_id,
            "long_term_summary": str(state.get("long_term_summary") or ""),
            "recent_turns": medium_turns,
            "previous_turn": previous_turn,
            "available_case_refs": available_refs,
            "long_term_reference_types": list(state.get("long_term_reference_types") or []),
            "previous_intent": str(previous_turn.get("intent") or "") or None,
            "covered_message_id": int(state.get("covered_message_id") or 0),
        }
        estimated = self._estimate_tokens(packet)
        packet["budget"] = {
            "token_budget": self.token_budget,
            "reserve_ratio": self.reserve_ratio,
            "history_limit": int(self.token_budget * (1.0 - self.reserve_ratio)),
            "estimated_tokens": estimated,
            "compressed": bool(state.get("long_term_summary")),
        }
        return packet

    def _medium_turn(self, turn: dict[str, Any]) -> dict[str, Any]:
        """较近但非上一轮的内容使用中等精度摘要。"""
        return {
            "user_message_id": turn.get("user_message_id", 0),
            "assistant_message_id": turn.get("assistant_message_id", 0),
            "question": self._compact_text(turn.get("question", ""), 320),
            "answer_summary": self._compact_text(turn.get("answer_summary", ""), 260),
            "agent_type": turn.get("agent_type", ""),
            "intent": turn.get("intent", ""),
            "retrieval_mode": turn.get("retrieval_mode", ""),
            "reference_type": turn.get("reference_type", "none"),
            "case_refs": turn.get("case_refs") or [],
            "conditions": turn.get("conditions") or {},
        }

    # ---------- 个例引用与目录 ----------

    def _case_refs(self, items: list[Any], limit: int = 20) -> list[dict[str, Any]]:
        """按 case_id 去重，保留指代和本地检索所需的最小字段。"""
        result: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            case_id = str(item.get("case_id") or "").strip()
            if not case_id or case_id in seen:
                continue
            seen.add(case_id)
            result.append({
                "case_id": case_id,
                "title": str(item.get("title") or item.get("case_title") or ""),
                "date_range": str(item.get("date_range") or ""),
                "disaster_types": [str(value) for value in (item.get("disaster_types") or [])[:8]],
                "affected_areas": [str(value) for value in (item.get("affected_areas") or [])[:8]],
                "source_pdf": str(item.get("source_pdf") or ""),
                "reference_type": str(item.get("reference_type") or "knowledge_case"),
            })
            if len(result) >= limit:
                break
        return result

    def _catalog(self) -> tuple[dict[str, dict[str, Any]] | None, str]:
        """读取当前标准个例并生成稳定版本号；读取失败不破坏已有会话记忆。"""
        if self.case_provider is None:
            return None, ""
        try:
            cases = list(self.case_provider() or [])
        except Exception:
            return None, ""
        catalog: dict[str, dict[str, Any]] = {}
        version_rows: list[str] = []
        for case in cases:
            item = case if isinstance(case, dict) else {
                key: getattr(case, key, None)
                for key in ("case_id", "title", "date_range", "disaster_types", "affected_areas", "source_pdf")
            }
            case_id = str(item.get("case_id") or "").strip()
            if not case_id:
                continue
            canonical = {
                "case_id": case_id,
                "title": str(item.get("title") or ""),
                "date_range": str(item.get("date_range") or ""),
                "disaster_types": [str(value) for value in (item.get("disaster_types") or [])[:8]],
                "affected_areas": [str(value) for value in (item.get("affected_areas") or [])[:8]],
                "source_pdf": str(item.get("source_pdf") or ""),
                "reference_type": "knowledge_case",
            }
            catalog[case_id] = canonical
            version_rows.append("|".join((case_id, canonical["title"], canonical["date_range"], canonical["source_pdf"])))
        digest = hashlib.sha256("\n".join(sorted(version_rows)).encode("utf-8")).hexdigest()
        return catalog, digest

    def _validate_state_case_refs(
        self,
        state: dict[str, Any],
        catalog: dict[str, dict[str, Any]] | None,
    ) -> None:
        """仅保留当前标准个例库真实存在的引用；目录缺失时保留原引用。"""
        if catalog is None:
            return

        def valid_refs(items: list[Any]) -> list[dict[str, Any]]:
            result: list[dict[str, Any]] = []
            seen: set[str] = set()
            for item in items or []:
                if not isinstance(item, dict):
                    continue
                case_id = str(item.get("case_id") or "").strip()
                if case_id in catalog and case_id not in seen:
                    seen.add(case_id)
                    result.append(dict(catalog[case_id]))
            return result

        for turn in state.get("recent_turns") or []:
            if isinstance(turn, dict):
                turn["case_refs"] = valid_refs(turn.get("case_refs") or [])
                turn_source = self._turn_reference_type(turn)
                turn["reference_type"] = turn_source if turn_source != "none" else (
                    "knowledge_case" if turn["case_refs"] else "none"
                )
        state["long_term_case_refs"] = valid_refs(state.get("long_term_case_refs") or [])
        state["long_term_reference_types"] = [
            value
            for value in dict.fromkeys(str(item) for item in state.get("long_term_reference_types") or [])
            if value in {"knowledge_case", "external_process", "aggregate_result"}
        ]

    @staticmethod
    def _turn_reference_type(turn: dict[str, Any]) -> str:
        """区分库内个例、Smart 外部过程和普通聚合结果，供意图模型理解实体来源。"""
        agent_type = str(turn.get("agent_type") or "")
        if agent_type == "smart_case_match":
            return "external_process"
        if str(turn.get("retrieval_mode") or "").startswith("structured_cases") and not turn.get("case_refs"):
            return "aggregate_result"
        return "none"

    @staticmethod
    def _intent_from_agent(agent_type: str, metadata: dict[str, Any]) -> str:
        """把实际执行的 Agent 映射回意图白名单。"""
        if agent_type == "smart_case_match":
            return "similar_case_match"
        if agent_type == "document_rag":
            return "rag"
        if agent_type == "case_multidim_search":
            return "multidim_search"
        route = metadata.get("intent") or ""
        return str(route or "")

    # ---------- 文本压缩工具 ----------

    @staticmethod
    def _compact_text(value: Any, limit: int) -> str:
        """按句子边界压缩文本，避免在普通词语中间生硬截断。"""
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if len(text) <= limit:
            return text
        prefix = text[:limit]
        boundary = max(prefix.rfind("。"), prefix.rfind("；"), prefix.rfind("！"), prefix.rfind("？"))
        return (prefix[: boundary + 1] if boundary >= int(limit * 0.55) else prefix.rstrip("，；、 ") + "…")

    @staticmethod
    def _progressive_compact(value: str, limit: int) -> str:
        """更早内容保留极简开头和较新的详细尾部，实现随时间逐级压缩。"""
        text = str(value or "").strip()
        if len(text) <= limit:
            return text
        head = ConversationMemoryManager._compact_text(text[:700], 360)
        tail = text[-(limit - len(head) - 18):].lstrip()
        return f"早期摘要：{head}\n……\n较近摘要：{tail}"

    @staticmethod
    def _estimate_tokens(value: Any) -> int:
        """用中日韩字符和其他字符的比例估算模型 token，占用只用于触发压缩。"""
        text = (
            json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if not isinstance(value, str)
            else value
        )
        cjk = len(re.findall(r"[\u3400-\u9fff]", text))
        other = len(re.sub(r"[\s\u3400-\u9fff]", "", text))
        return cjk + max(1, other // 4)

    @staticmethod
    def _new_state() -> dict[str, Any]:
        """返回新的分层记忆状态。"""
        return {
            "version": 2,
            "covered_message_id": 0,
            "recent_turns": [],
            "long_term_summary": "",
            "long_term_case_refs": [],
            "long_term_reference_types": [],
            "knowledge_version": "",
            "estimated_context_tokens": 0,
        }

    def _empty_packet(self, session_id: str) -> dict[str, Any]:
        """无会话时返回结构稳定的空记忆包。"""
        return self._packet(session_id, self._new_state())


LOGGER = logging.getLogger("uvicorn.error")
