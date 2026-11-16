# -*- coding: utf-8 -*-
"""跨会话长期记忆服务：Redis 画像缓存 + PG 权威 + Milvus 可重建索引。"""
from __future__ import annotations

import logging
import re
from typing import Any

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
            return cached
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
            candidates.append({
                "memory_id": f"memory-{index}-{user_id}",
                "user_id": str(user_id),
                "session_id": str(session_id),
                "memory_type": memory_type,
                "content": content[:500],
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
            row["summary"] = row.get("content")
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

    # ---------- 画像缓存 ----------

    def _profile_text(self, user_id: str, limit: int = 10) -> str:
        """从 PG 权威构建画像文本（active 记忆 + user_profiles 偏好）。"""
        lines: list[str] = []
        profile = self.repository.profile_get(user_id)
        if profile:
            preferences = profile.get("preferences") or {}
            for key, value in preferences.items():
                value_text = str(value or "").strip()
                if value_text:
                    lines.append(f"{key}：{value_text}")
        for memory in self.repository.list_active(user_id, limit=max(1, int(limit))):
            content = str(memory.get("content") or "").strip()
            if content:
                lines.append(content)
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
