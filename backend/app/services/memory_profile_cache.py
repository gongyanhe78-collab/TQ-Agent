# -*- coding: utf-8 -*-
"""长期记忆服务的命中转换、偏好分类摘要与用户画像缓存 Mixin。"""

from __future__ import annotations

import logging
import re
from typing import Any

LOGGER = logging.getLogger("uvicorn.error")

# 明确表达偏好或习惯的稳定信号词，避免把单次事实误判为长期记忆。
_PREFERENCE_MARKERS = (
    "以后", "每次", "偏好", "重点关注", "请记得", "记得以后", "关注一下", "后续都",
)
# 常用灾种候选词，用于标记记忆类型。
_DISASTER_WORDS = ("暴雨", "冰雹", "大风", "沙尘", "暴雪", "洪涝", "干旱", "雷电")
_PROFILE_REDIS_KEY = "risk:user:{user_id}:profile"
_PROFILE_TEXT_LIMIT = 2000
# 问句/指令特征词：命中即认为记忆正文是"整段原始问句"，画像渲染时排除。
_RAW_QUERY_MARKERS = (
    "帮我分析", "请帮我", "作出预警", "帮我找", "请问", "分析一下", "检索",
)
# 偏好摘要窗口：标记后最多保留的字数，超出即截断。
_PREFERENCE_SUMMARY_WINDOW = 20


class MemoryProfileCacheMixin:
    """提供记忆命中转换、偏好分类摘要与画像缓存读写方法。"""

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
            偏好摘要（最长 60 字）；无有效信号返回空串。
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
