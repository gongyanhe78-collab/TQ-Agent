"""输入输出内容安全：敏感词双向过滤（阶段6）。

- check_input(text)：命中 blocked 词直接拦截（返回拦截原因）；
- sanitize_output(text)：把 masked 词与 blocked 词统一打码，防止模型输出违规内容；
- 复用 observability/logging 的凭据脱敏正则（统一入口），本模块只负责敏感词。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_WORDS_PATH = Path(__file__).resolve().parent / "sensitive_words.json"


class ContentBlockedError(ValueError):
    """输入命中敏感词被拦截：携带命中词供上层返回 422。"""


class ContentSafety:
    """敏感词检查与打码。

    参数说明：
        blocked_words: 命中即拦截的词列表。
        masked_words: 命中即打码的词列表（默认与 blocked 一致）。
        enabled: 是否启用；关闭时直接放行。
        action: "reject" 输入命中抛 ContentBlockedError；"mask" 仅打码放行。
    """

    def __init__(
        self,
        blocked_words: list[str] | None = None,
        masked_words: list[str] | None = None,
        *,
        enabled: bool = True,
        action: str = "reject",
    ) -> None:
        self.enabled = bool(enabled)
        self.action = str(action or "reject").lower()
        self.blocked_words = self._load_words(blocked_words, "blocked")
        self.masked_words = self._load_words(masked_words, "masked")
        # 大小写不敏感：中文无大小写，英文词用小写匹配。
        self._blocked_re = (
            re.compile("|".join(re.escape(w) for w in self.blocked_words), re.IGNORECASE)
            if self.blocked_words
            else None
        )
        self._masked_re = (
            re.compile("|".join(re.escape(w) for w in self.masked_words), re.IGNORECASE)
            if self.masked_words
            else None
        )

    @staticmethod
    def _load_words(words: list[str] | None, key: str) -> list[str]:
        """从 JSON 词库或显式列表加载敏感词。"""
        if words is not None:
            return [str(w).strip() for w in words if str(w).strip()]
        try:
            payload = json.loads(_WORDS_PATH.read_text(encoding="utf-8"))
            return [str(w).strip() for w in payload.get(key, []) if str(w).strip()]
        except (OSError, json.JSONDecodeError):
            return []

    def check_input(self, text: str) -> None:
        """检查用户输入；命中 blocked 词按 action 拦截或打码。

        参数说明：
            text: 用户问题原文。
        抛异常：
            ContentBlockedError：reject 模式命中 blocked 词时。
        """
        if not self.enabled or not text:
            return
        hit = self._match(self._blocked_re, text)
        if hit:
            if self.action == "reject":
                raise ContentBlockedError(f"输入包含敏感内容（{hit}），已被拦截")
            return

    def sanitize_output(self, text: str) -> str:
        """把输出中的敏感词打码为星号。

        参数说明：
            text: 模型输出正文。
        返回：
            打码后的文本。
        """
        if not self.enabled or not text:
            return text
        result = text
        if self._masked_re is not None:
            result = self._masked_re.sub(lambda m: "*" * len(m.group(0)), result)
        if self._blocked_re is not None:
            result = self._blocked_re.sub(lambda m: "*" * len(m.group(0)), result)
        return result

    @staticmethod
    def _match(pattern: re.Pattern[str] | None, text: str) -> str | None:
        """返回首个命中的敏感词原文。"""
        if pattern is None:
            return None
        found = pattern.search(text)
        return found.group(0) if found else None


__all__ = ["ContentBlockedError", "ContentSafety"]
