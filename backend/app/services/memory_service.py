# -*- coding: utf-8 -*-
"""跨会话长期记忆服务：Redis 画像缓存 + PG 权威 + Milvus 可重建索引。"""
from __future__ import annotations

import logging
import re
from typing import Any

from app.observability.metrics import record_memory_hit
from app.db.base import utc_now

LOGGER = logging.getLogger("uvicorn.error")

# 明确表达偏好或习惯的稳定信号词，避免把单次事实误判为长期记忆。
_PREFERENCE_MARKERS = (
    "以后", "每次", "偏好", "重点关注", "请记得", "记得以后", "关注一下", "后续都",
)
# 常用灾种候选词，用于标记记忆类型。
_DISASTER_WORDS = ("暴雨", "冰雹", "大风", "沙尘", "暴雪", "洪涝", "干旱", "雷电")
_PROFILE_REDIS_KEY = "risk:user:{user_id}:profile"
_PROFILE_TEXT_LIMIT = 2000
_AUTO_ACTIVE_CONFIDENCE = 0.85
# 问句/指令特征词：命中即认为记忆正文是"整段原始问句"，画像渲染时排除。
_RAW_QUERY_MARKERS = (
    "帮我分析", "请帮我", "作出预警", "帮我找", "请问", "分析一下", "检索",
)
# 偏好摘要最大长度，禁止把整段原始问句写入记忆正文。
_PREFERENCE_SUMMARY_LIMIT = 60
# 偏好摘要窗口：标记后最多保留的字数，超出即截断。
_PREFERENCE_SUMMARY_WINDOW = 20


class MemoryService:
    """以 PostgreSQL 为权威、Milvus 为可重建索引、Redis 为画像热缓存的长期记忆门面。

    参数说明：
        repository: MemoryRepository（PG 权威事实）。
        vector_store: MilvusMemoryStore（可重建向量索引，可为 None）。
        redis_client: RedisClient（画像缓存 `risk:user:{user_id}:profile`）。
        embedding_client: DashScopeEmbeddingClient（生成向量，可为 None）。
        profile_ttl_seconds: 画像缓存 TTL（秒）。
    """

    def __init__(
        self,
        *,
        repository: Any,
        vector_store: Any | None = None,
        redis_client: Any | None = None,
        embedding_client: Any | None = None,
        profile_ttl_seconds: int = 1800,
    ) -> None:
        self.repository = repository
        self.vector_store = vector_store
        self.redis_client = redis_client
        self.embedding_client = embedding_client
        self.profile_ttl_seconds = max(60, int(profile_ttl_seconds))

    # ---------- 上下文注入（一进会话即取） ----------

    def context_for_user(
        self,
        user_id: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """返回当前用户记忆上下文；向量召回失败时结构化降级 PG。"""
        memories: list[dict[str, Any]] = []
        fallback_structured = False
        query_embedding = self._query_embedding()
        if query_embedding and self.vector_store is not None:
            try:
                hits = self.vector_store.query_by_user(
                    user_id,
                    query_embedding,
                    top_k=max(1, int(limit)),
                )
                memories = [self._hit_to_memory(hit) for hit in hits]
            except Exception as exc:
                LOGGER.warning("[记忆] 向量召回失败，已结构化降级: %s", exc)
                memories = []
        if not memories:
            fallback_structured = True
            memories = self.repository.list_active(
                user_id,
                limit=max(1, int(limit)),
            )
        return {
            "user_id": str(user_id),
            "memories": memories,
            "fallback_structured": bool(fallback_structured),
        }

    def context_text_for_user(
        self,
        user_id: str,
        limit: int = 10,
    ) -> str:
        """把当前用户记忆上下文压缩为回答前缀文本；Redis 画像缓存优先。"""
        cached = self._profile_cache_get(user_id)
        if cached is not None:
            record_memory_hit(True)
            return cached
        record_memory_hit(False)
        text = self._profile_text(user_id, limit=limit)
        self._profile_cache_set(user_id, text)
        return text

    # ---------- 记忆列表与编辑 ----------

    def list_for_user(self, user_id: str, limit: int = 50) -> dict[str, Any]:
        """记忆管理页：active 与 candidate 合并列表。"""
        memories = self.repository.list_all(user_id, limit=max(1, int(limit)))
        return {"user_id": str(user_id), "memories": memories}

    def activate(self, user_id: str, memory_id: str) -> dict[str, Any]:
        """候选→active：同步更新 PG + 向量索引并清画像缓存。"""
        memory = self.repository.get(user_id, memory_id)
        if memory is None:
            return {"status": "not_found", "memory_id": memory_id, "user_id": user_id}
        if memory.get("status") != "active":
            self.repository.update_status(user_id, memory_id, "active")
        updated = self.repository.get(user_id, memory_id) or memory
        self._upsert_vector(updated)
        self._profile_cache_invalidate(user_id)
        return {"status": "active", "memory_id": memory_id, "memory": updated}

    def update(
        self,
        user_id: str,
        memory_id: str,
        *,
        content: str | None = None,
        memory_type: str | None = None,
        confidence: float | None = None,
    ) -> dict[str, Any]:
        """修改记忆正文/类型/置信度，同步刷新向量与画像缓存。"""
        updated = self.repository.update_content(
            user_id,
            memory_id,
            content=content,
            memory_type=memory_type,
            confidence=confidence,
        )
        if updated is None:
            return {"status": "not_found", "memory_id": memory_id, "user_id": user_id}
        self._upsert_vector(updated)
        self._profile_cache_invalidate(user_id)
        return {"status": "updated", "memory_id": memory_id, "memory": updated}

    def delete(self, user_id: str, memory_id: str) -> dict[str, Any]:
        """软删除权威记忆，并联动删除向量与清理画像缓存。"""
        deleted = self.repository.soft_delete(user_id, memory_id)
        if not deleted:
            return {"status": "not_found", "memory_id": memory_id, "user_id": user_id}
        if self.vector_store is not None:
            try:
                self.vector_store.delete_memories([memory_id], user_id=user_id)
            except Exception as exc:
                LOGGER.warning("[记忆] 向量删除失败，进入可重试清单: %s", exc)
        self._profile_cache_invalidate(user_id)
        return {"status": "deleted", "memory_id": memory_id, "user_id": user_id}

    def delete_all_for_user(self, user_id: str) -> dict[str, Any]:
        """清空指定用户全部 active/candidate 画像（admin 记忆治理）。

        软删权威事实并联动清理向量索引与画像缓存。

        参数说明：
            user_id: 目标用户编号。
        返回：
            {"status": "deleted"|"not_found", "deleted": 条数, "user_id": ...}。
        """
        deleted_ids = self.repository.soft_delete_user_memories(user_id)
        if not deleted_ids:
            return {"status": "not_found", "deleted": 0, "user_id": user_id}
        if self.vector_store is not None:
            try:
                self.vector_store.delete_memories(deleted_ids, user_id=user_id)
            except Exception as exc:
                LOGGER.warning("[记忆] 批量删除向量失败: %s", exc)
        self._profile_cache_invalidate(user_id)
        return {"status": "deleted", "deleted": len(deleted_ids), "user_id": user_id}

    # ---------- 候选抽取与确认 ----------

    def extract_candidates(
        self,
        *,
        user_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        source_message_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """只从明确偏好、区域、灾种和分析习惯中提取候选记忆。"""
        candidates: list[dict[str, Any]] = []
        for index, message in enumerate(messages):
            if str(message.get("role") or "") != "user":
                continue
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            memory_type, confidence = self._classify(content)
            if memory_type is None:
                continue
            # 二期治理：只写结构化摘要，禁止把整段原始问句写入长期记忆。
            summary = self._summarize_preference(content, memory_type)
            if not summary:
                continue
            candidates.append({
                "memory_id": f"memory-{index}-{user_id}",
                "user_id": str(user_id),
                "session_id": str(session_id),
                "memory_type": memory_type,
                "content": summary[:_PREFERENCE_SUMMARY_LIMIT],
                "confidence": confidence,
                "sensitivity": "normal",
                "status": "candidate",
                "source_message_id": (
                    int(source_message_id) if source_message_id is not None else None
                ),
                "version": 1,
                "metadata": {
                    "extracted_at": utc_now().isoformat(),
                    "message_index": index,
                },
            })
        return candidates

    def ingest_candidates(
        self,
        user_id: str,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """写 PG 候选；同信号连续 ≥2 次或置信度 ≥0.85 自动置 active。

        参数说明：
            user_id: 当前用户编号。
            candidates: extract_candidates 的输出。
        返回：
            每条的最终记忆字典（active/candidate）。
        """
        results: list[dict[str, Any]] = []
        for candidate in candidates or []:
            content = str(candidate.get("content") or "").strip()
            if not content:
                continue
            confidence = float(candidate.get("confidence") or 0.0)
            existing = self.repository.find_by_content(user_id, content)
            if existing is None:
                status = "active" if confidence >= _AUTO_ACTIVE_CONFIDENCE else "candidate"
                created = self.repository.create(
                    user_id=user_id,
                    content=content,
                    memory_type=str(candidate.get("memory_type") or "preference"),
                    confidence=confidence,
                    status=status,
                    source_session_id=candidate.get("session_id"),
                    source_message_id=candidate.get("source_message_id"),
                    metadata={"occurrences": 1, "extracted_at": utc_now().isoformat()},
                )
                if status == "active":
                    self._upsert_vector(created)
                self._profile_cache_invalidate(user_id)
                results.append(created)
                continue
            occurrences = int((existing.get("metadata") or {}).get("occurrences") or 1) + 1
            metadata = dict(existing.get("metadata") or {})
            metadata["occurrences"] = occurrences
            if (
                existing.get("status") == "candidate"
                and (occurrences >= 2 or confidence >= _AUTO_ACTIVE_CONFIDENCE)
            ):
                # 先持久化 occurrences，再激活，保证激活后元数据完整。
                self.repository.update_content(
                    user_id,
                    existing["memory_id"],
                    metadata=metadata,
                )
                self.repository.update_status(user_id, existing["memory_id"], "active")
                activated = self.repository.get(user_id, existing["memory_id"]) or existing
                self._upsert_vector(activated)
                self._profile_cache_invalidate(user_id)
                results.append(activated)
            else:
                self.repository.update_content(
                    user_id,
                    existing["memory_id"],
                    content=content,
                    confidence=confidence,
                    metadata=metadata,
                )
                results.append(existing)
        return results

    def upsert_profile_extractions(
        self,
        user_id: str,
        extractions: list[dict[str, Any]],
        *,
        source_session_id: str | None = None,
        source_message_id: int | None = None,
        default_status: str = "active",
        min_confidence: float = 0.6,
        low_confidence: str = "keep",
    ) -> list[dict[str, Any]]:
        """把 LLM 提取的结构化画像字段幂等写入 memory_items（合并去重）。

        同一用户同一 (category, field_key) 只保留一条当前生效行（覆盖升级，
        version+1），与 user_profiles.preferences 的增量合并语义等价；
        无画像（has_profile=false）时调用方不会传 extractions，本方法不写任何行。

        参数说明：
            user_id: 当前用户编号。
            extractions: ProfileExtractor 归一化后的字段列表（含 category/key/
                value/confidence/summary/quote/custom_key）。
            source_session_id: 提取来源会话编号。
            source_message_id: 提取覆盖到的最新消息编号。
            default_status: 置信度达标时的默认状态（默认 active）。
            min_confidence: 置信度阈值；低于阈值按 low_confidence 策略处理。
            low_confidence: keep=写 candidate；discard=丢弃。
        返回：
            写入/更新后的记忆字典列表。
        """
        results: list[dict[str, Any]] = []
        changed = False
        for item in extractions or []:
            confidence = float(item.get("confidence") or 0.0)
            if confidence < float(min_confidence or 0.0):
                if low_confidence != "keep":
                    continue
                status = "candidate"
            else:
                status = str(default_status or "active") or "active"
            created = self.repository.upsert_profile_field(
                user_id,
                category=str(item.get("category") or "other"),
                field_key=str(item.get("key") or ""),
                field_value=str(item.get("value") or ""),
                summary=str(item.get("summary") or ""),
                confidence=confidence,
                status=status,
                source_session_id=source_session_id,
                source_message_id=source_message_id,
                extraction_mode="llm",
                metadata={
                    "quote": str(item.get("quote") or ""),
                    "custom_key": bool(item.get("custom_key")),
                    "extracted_at": utc_now().isoformat(),
                },
            )
            if created:
                results.append(created)
                changed = True
                if created.get("status") == "active":
                    self._upsert_vector(created)
        if changed:
            self._profile_cache_invalidate(user_id)
        return results

    # ---------- 内部实现 ----------

    def _query_embedding(self) -> list[float] | None:
        """生成记忆召回查询向量；云端向量不可用时返回 None。"""
        client = self.embedding_client
        if client is None or not getattr(client, "is_available", lambda: False)():
            return None
        try:
            return list(client.embed_query("用户长期关注的气象灾害与偏好"))
        except Exception as exc:
            LOGGER.warning("[记忆] 查询向量生成失败: %s", exc)
            return None

    def _upsert_vector(self, memory: dict[str, Any]) -> None:
        """把一条记忆写入向量索引（失败不阻塞，PG 权威仍在）。"""
        if self.vector_store is None or self.embedding_client is None:
            return
        if not self.embedding_client.is_available():
            return
        try:
            vectors = self.embedding_client.embed_texts([memory.get("content") or ""])
            row = dict(memory)
            row["dense_vector"] = list(vectors[0]) if vectors else []
            row["summary"] = row.get("summary") or row.get("content")
            self.vector_store.upsert_memories([row])
        except Exception as exc:
            LOGGER.warning("[记忆] 向量写入失败，PG 权威仍保留: %s", exc)

    def _hit_to_memory(self, hit: Any) -> dict[str, Any]:
        """把向量命中投影为接口可见的记忆字段，不暴露原始向量。"""
        if isinstance(hit, dict):
            return dict(hit)
        metadata = dict(getattr(hit, "metadata", {}) or {})
        return {
            "memory_id": str(getattr(hit, "chunk_id", "")),
            "user_id": str(metadata.get("user_id") or ""),
            "memory_type": str(metadata.get("memory_type") or ""),
            "content": str(getattr(hit, "content", "")),
            "confidence": 0.0,
            "sensitivity": str(metadata.get("sensitivity") or "normal"),
            "status": str(metadata.get("status") or "active"),
            "version": int(metadata.get("version") or 1),
            "source_message_id": metadata.get("source_message_id"),
            "metadata": {},
        }

    def _classify(self, content: str) -> tuple[str | None, float]:
        """判断消息是否包含明确的长期记忆信号并给出类型与置信度。"""
        if not any(marker in content for marker in _PREFERENCE_MARKERS):
            return None, 0.0
        if any(word in content for word in _DISASTER_WORDS):
            return "preference", 0.85
        if re.search(r"关注[^，。；]*?(区域|地区|市|县|省)", content):
            return "region", 0.8
        if any(word in content for word in ("分析", "报告", "结论")):
            return "habit", 0.6
        return "preference", 0.5

    def _summarize_preference(self, content: str, memory_type: str) -> str:
        """把含偏好信号的消息压缩为结构化摘要，禁止整段原始问句入库。

        参数说明：
            content: 用户消息原文。
            memory_type: _classify 判定的记忆类型（preference/region/habit）。
        返回：
            偏好摘要（最长 _PREFERENCE_SUMMARY_LIMIT 字）；无有效信号返回空串。
        """
        text = str(content or "").strip()
        if not text:
            return ""
        # region：优先抽取「关注 XX 区域/地区/市/县/省」片段。
        if memory_type == "region":
            match = re.search(r"关注[^，。；！？\n]{0,24}?(区域|地区|市|县|省)", text)
            if match:
                return match.group(0).strip()[:_PREFERENCE_SUMMARY_WINDOW]
        # 通用：以最早出现的偏好标记为锚点，截取标记到句末的短窗口作为摘要。
        positions = [
            (text.index(marker), marker)
            for marker in _PREFERENCE_MARKERS
            if marker in text
        ]
        if not positions:
            return ""
        start, marker = min(positions, key=lambda item: item[0])
        segment = text[start:]
        # 截断到句末标点或逗号，避免把后续正文/指令一起带进摘要。
        for separator in ("。", "！", "？", "；", "，", "、", "\n"):
            index = segment.find(separator)
            if index > 0:
                segment = segment[:index]
                break
        summary = segment.strip()
        # 摘要只剩标记本身视为无有效偏好，丢弃。
        if len(summary) <= len(marker):
            return ""
        # 二次保护：即使没有分隔符，也只保留标记后的短窗口。
        return summary[:_PREFERENCE_SUMMARY_WINDOW]

    @staticmethod
    def _is_raw_query_like(content: str) -> bool:
        """判断记忆正文是否疑似整段原始问句（非结构化偏好摘要）。

        参数说明：
            content: 记忆正文。
        返回：
            True 表示疑似原文，画像渲染时排除。
        """
        text = str(content or "").strip()
        if not text:
            return True
        # 偏好摘要通常很短；超长基本是整段原文。
        if len(text) > 80:
            return True
        if text.endswith("？") or text.endswith("?"):
            return True
        return any(marker in text for marker in _RAW_QUERY_MARKERS)

    # ---------- 画像缓存 ----------

    def _profile_text(self, user_id: str, limit: int = 10) -> str:
        """从 memory_items 权威构建画像文本（结构化 key：value + legacy 摘要）。

        memory_items 已合并 user_profiles 成为唯一长期记忆/画像事实表，
        画像文本直接读 active 结构化行渲染为「key：value」；legacy 存量行
        仍按摘要内容渲染并过滤原始问句型记忆。

        参数说明：
            user_id: 当前用户编号。
            limit: 参与画像的 active 记忆条数上限。
        返回：
            画像文本（≤ _PROFILE_TEXT_LIMIT 字）。
        """
        lines: list[str] = []
        memories = self.repository.list_active(
            user_id, limit=max(1, int(limit) * 2)
        )
        seen: set[str] = set()
        for memory in memories:
            field_key = str(memory.get("field_key") or "").strip()
            field_value = str(memory.get("field_value") or "").strip()
            if field_key and field_value:
                line = f"{field_key}：{field_value}"
            else:
                content = str(memory.get("content") or "").strip()
                if not content or self._is_raw_query_like(content):
                    continue
                line = content
            # 归一化去重（折叠空白），避免同一偏好多份重复。
            normalized = "".join(line.split())
            if normalized in seen:
                continue
            seen.add(normalized)
            lines.append(line)
            if len(lines) >= max(1, int(limit)):
                break
        return "；".join(lines)[:_PROFILE_TEXT_LIMIT]

    def _profile_key(self, user_id: str) -> str:
        """构造用户画像缓存键。"""
        return _PROFILE_REDIS_KEY.format(user_id=str(user_id or "").strip())

    def _profile_cache_get(self, user_id: str) -> str | None:
        """读取画像缓存；无缓存或 Redis 不可用返回 None。"""
        if self.redis_client is None:
            return None
        try:
            value = self.redis_client.get_json(self._profile_key(user_id))
            if isinstance(value, dict) and "text" in value:
                return str(value["text"])
        except Exception as exc:
            LOGGER.warning("[记忆] 画像缓存读取失败: %s", exc)
        return None

    def _profile_cache_set(self, user_id: str, text: str) -> None:
        """回填画像缓存并续期 TTL（失败静默）。"""
        if self.redis_client is None:
            return
        try:
            self.redis_client.set_json(
                self._profile_key(user_id),
                {"text": text},
                ttl_seconds=self.profile_ttl_seconds,
            )
        except Exception as exc:
            LOGGER.warning("[记忆] 画像缓存回填失败: %s", exc)

    def _profile_cache_invalidate(self, user_id: str) -> None:
        """删除画像缓存，让记忆增删改立即生效（失败静默）。"""
        if self.redis_client is None:
            return
        try:
            self.redis_client.delete(self._profile_key(user_id))
        except Exception as exc:
            LOGGER.warning("[记忆] 画像缓存清理失败: %s", exc)
