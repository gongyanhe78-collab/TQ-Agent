# -*- coding: utf-8 -*-
"""长期用户画像 LLM 结构化提取模块。

职责：判断一段会话是否含可跨会话复用的画像信号，若有则调用大模型提取
结构化字段（category / key / value / confidence / summary），并做 key 收敛、
去重与置信度过滤；普通问答对话返回 has_profile=false，不产生任何画像行。

触发时机由 ProfileExtractionTaskService 控制（切会话 / 空闲定时 / 兜底扫描），
本模块只负责"判定 + 提取"，不直接写库。
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger("uvicorn.error")

# 画像类别与结构化键的预定义收敛集合（模型尽量映射到这里）。
_CANONICAL_CATEGORIES = (
    "preference", "region", "disaster", "habit", "style", "identity", "other",
)
_CATEGORY_SYNONYMS = {
    "偏好": "preference", "preference": "preference", "回复偏好": "preference",
    "关注区域": "region", "区域": "region", "region": "region", "地区": "region",
    "关注灾种": "disaster", "灾种": "disaster", "disaster": "disaster", "灾害": "disaster",
    "分析习惯": "habit", "习惯": "habit", "habit": "habit", "工作习惯": "habit",
    "风格": "style", "style": "style", "汇报风格": "style", "回复风格": "style",
    "身份": "identity", "identity": "identity", "单位": "identity", "岗位": "identity",
}
_CATEGORY_KEYS = {
    "preference": ("回复格式", "汇报风格", "其他"),
    "region": ("关注区域",),
    "disaster": ("关注灾种",),
    "habit": ("分析习惯",),
    "style": ("回复格式", "汇报风格"),
    "identity": ("单位", "身份"),
    "other": ("其他",),
}
# 预筛信号词：命中任一词才值得调用模型（省成本）；身份/单位类另有专属词。
_PROFILE_SIGNAL_MARKERS = (
    "以后", "每次", "偏好", "重点关注", "请记得", "记得以后", "关注一下",
    "后续都", "喜欢", "习惯", "风格", "格式", "用表格", "简洁",
)
_IDENTITY_MARKERS = ("我是", "我们单位", "我们公司", "我负责", "我在", "我的岗位")
# 预筛跳过阈值：全部用户消息都很短且无信号词时，直接判定无画像（不调模型）。
_PRESCREEN_SHORT_LIMIT = 60


@dataclass
class ProfileExtractionResult:
    """一次会话画像提取的结构化结果。

    参数说明：
        has_profile: 会话是否包含可复用画像信号（false 时不写任何行）。
        extractions: 结构化字段列表，元素含
            category/key/value/confidence/summary/quote/custom_key。
        raw: 模型原始返回文本（可观测用，可为空）。
    """

    has_profile: bool = False
    extractions: list[dict[str, Any]] = field(default_factory=list)
    raw: str = ""


class ProfileExtractor:
    """调用大模型从会话消息中提取结构化用户画像。

    参数说明：
        chat_client: DashScopeChatClient（复用模型客户端与熔断）。
        prompt_registry: PromptRegistry（可空；注册 profile.extract 模板后优先使用）。
        settings: 项目配置（提取模型 / 超时 / 开关）。
    """

    PROMPT_NAME = "profile.extract"

    def __init__(
        self,
        chat_client: Any,
        prompt_registry: Any | None = None,
        settings: Any | None = None,
    ) -> None:
        self.chat_client = chat_client
        self.prompt_registry = prompt_registry
        self.settings = settings
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="profile-extract")

    # ---------- 对外入口 ----------

    def extract(
        self,
        user_id: str,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str | None = None,
    ) -> ProfileExtractionResult:
        """对会话增量消息执行画像提取（同步调用，供后台线程使用）。

        参数说明：
            user_id: 会话所属用户编号。
            session_id: 会话编号。
            messages: 该会话新增的消息列表（含 role/content/message_id）。
            model: 提取专用模型；为空复用聊天默认模型。
        返回：
            结构化提取结果；预筛跳过 / 无画像 / 失败降级时返回空结果。
        """
        if self._should_skip(messages):
            return ProfileExtractionResult(has_profile=False, raw="")
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(messages)
        timeout_seconds = self._timeout_seconds()
        try:
            future = self._executor.submit(
                self._call_model,
                system_prompt,
                user_prompt,
                model,
            )
            content = future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            LOGGER.warning(
                "[画像提取] 模型调用超时 session_id=%s（%ss）", session_id, timeout_seconds
            )
            return ProfileExtractionResult(has_profile=False, raw="")
        except Exception as exc:  # noqa: BLE001 - 提取失败不影响主链路
            LOGGER.warning("[画像提取] 模型调用失败 session_id=%s: %s", session_id, exc)
            return ProfileExtractionResult(has_profile=False, raw="")
        result = self._parse_response(content)
        result.raw = str(content or "")[:2000]
        return result

    # ---------- 提示词 ----------

    def _build_system_prompt(self) -> str:
        """构造画像提取系统提示词；优先使用 PromptRegistry 注册的模板。"""
        if self.prompt_registry is not None:
            try:
                template = self.prompt_registry.get_prompt(self.PROMPT_NAME)
                if template and template.get("content"):
                    return str(template["content"])
            except Exception as exc:  # noqa: BLE001 - 模板异常回退内置默认
                LOGGER.warning("[画像提取] 模板读取失败，使用内置默认: %s", exc)
        return DEFAULT_PROFILE_EXTRACT_PROMPT

    def _build_user_prompt(self, messages: list[dict[str, Any]]) -> str:
        """把会话增量消息压缩为对话文本，限制输入规模。"""
        lines: list[str] = []
        for message in messages[:50]:
            role = "用户" if str(message.get("role") or "") == "user" else "助手"
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"{role}：{content[:2000]}")
        return "\n".join(lines)

    # ---------- 模型调用与解析 ----------

    def _call_model(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None,
    ) -> str:
        """调用聊天模型并返回正文文本。"""
        response = self.chat_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            model=model or None,
        )
        return str(response.get("content") or "")

    def _parse_response(self, content: str) -> ProfileExtractionResult:
        """解析模型 JSON 输出，做 key 收敛、去重与字段归一。"""
        payload = self._extract_json(str(content or ""))
        if payload is None:
            return ProfileExtractionResult(has_profile=False, raw=str(content or ""))
        has_profile = bool(payload.get("has_profile"))
        raw_items = payload.get("extractions") or []
        extractions: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            normalized = self._normalize_item(item)
            if not normalized:
                continue
            dedup_key = (normalized["category"], normalized["key"])
            if dedup_key in seen:
                # 同一 (category, key) 只保留置信度更高的一条。
                index = next(
                    i for i, existing in enumerate(extractions)
                    if (existing["category"], existing["key"]) == dedup_key
                )
                if normalized["confidence"] > extractions[index]["confidence"]:
                    extractions[index] = normalized
                continue
            seen.add(dedup_key)
            extractions.append(normalized)
        if not has_profile or not extractions:
            return ProfileExtractionResult(has_profile=False, raw=str(content or ""))
        return ProfileExtractionResult(
            has_profile=True,
            extractions=extractions,
            raw=str(content or ""),
        )

    def _normalize_item(self, item: dict[str, Any]) -> dict[str, Any] | None:
        """归一化单条提取：类别/键收敛到预定义集合，过滤空值。"""
        raw_category = str(item.get("category") or "").strip()
        raw_key = str(item.get("key") or "").strip()
        value = str(item.get("value") or "").strip()
        if not value:
            return None
        category = _CATEGORY_SYNONYMS.get(raw_category, raw_category)
        if category not in _CANONICAL_CATEGORIES:
            category = "other"
        allowed_keys = _CATEGORY_KEYS.get(category, _CATEGORY_KEYS["other"])
        custom_key = raw_key not in allowed_keys
        key = raw_key if raw_key else allowed_keys[0]
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        summary = str(item.get("summary") or "").strip() or f"{key}：{value}"
        return {
            "category": category,
            "key": key,
            "value": value,
            "confidence": confidence,
            "summary": summary,
            "quote": str(item.get("quote") or "").strip(),
            "custom_key": custom_key,
        }

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any] | None:
        """从模型输出中提取 JSON 对象（容忍 ```json 包裹与前后说明文字）。"""
        text = str(content or "").strip()
        if not text:
            return None
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    # ---------- 预筛与配置 ----------

    def _should_skip(self, messages: list[dict[str, Any]]) -> bool:
        """预筛：完全无画像信号且消息短/普通问句时跳过，不调模型（省成本）。"""
        user_messages = [
            str(message.get("content") or "").strip()
            for message in messages
            if str(message.get("role") or "") == "user"
        ]
        user_messages = [text for text in user_messages if text]
        if not user_messages:
            return True
        for text in user_messages:
            if any(marker in text for marker in _PROFILE_SIGNAL_MARKERS):
                return False
            if any(marker in text for marker in _IDENTITY_MARKERS):
                return False
            if len(text) > _PRESCREEN_SHORT_LIMIT:
                return False
        return True

    def _timeout_seconds(self) -> int:
        """读取提取超时配置，默认 30 秒。"""
        if self.settings is None:
            return 30
        try:
            return max(5, int(getattr(self.settings, "memory_extract_timeout_seconds", 30)))
        except (TypeError, ValueError):
            return 30

    def close(self) -> None:
        """释放提取线程池（应用退出时调用）。"""
        self._executor.shutdown(wait=False, cancel_futures=True)


DEFAULT_PROFILE_EXTRACT_PROMPT = (
    "你是一个长期用户画像提取器。请分析以下「用户与助手的气象问答对话」，"
    "判断其中是否存在可以跨会话复用的长期用户画像信号。\n"
    "\n"
    "只提取以下类别的长期画像：\n"
    "- 用户偏好（回复格式、汇报风格、展示方式等，如“以后用表格”）\n"
    "- 关注区域（地理位置、行政区域，如“关注晋北地区”）\n"
    "- 关注灾种（暴雨、冰雹、大风、干旱等灾害类型）\n"
    "- 分析习惯（固定流程、时间范围、对比习惯等）\n"
    "- 回复/汇报风格（详略、语气、格式要求）\n"
    "- 身份/单位（所属单位、岗位）\n"
    "\n"
    "严格边界：以下内容【不是】画像，一律不得提取：\n"
    "- 单次事实（如“今天山西下了暴雨”）\n"
    "- 普通问答请求（如“帮我分析…”“检索…”“某年降水量是多少”）\n"
    "- 数据查询、临时任务、客套话\n"
    "\n"
    "输出要求：只输出 JSON，不要输出任何解释文字：\n"
    '{"has_profile": true/false, "extractions": [{"category": "disaster|region|habit|style|identity|preference|other", '
    '"key": "关注灾种|关注区域|分析习惯|回复格式|汇报风格|单位|身份|其他", '
    '"value": "简洁值，如：暴雨、冰雹", "confidence": 0到1的小数, '
    '"summary": "一句话摘要", "quote": "对话中的原文依据，可为空"}]}\n'
    "\n"
    "说明：\n"
    "- 普通对话必须 has_profile=false 且 extractions=[]；有画像才 has_profile=true。\n"
    "- category 与 key 尽量用上面给出的枚举；无法归类时 category=other、key=其他。\n"
    "- confidence 表示确定程度，依据不足时降低 confidence。"
)

__all__ = ["DEFAULT_PROFILE_EXTRACT_PROMPT", "ProfileExtractionResult", "ProfileExtractor"]
