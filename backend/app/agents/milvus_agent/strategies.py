"""Milvus 子 Agent 内部策略：查询文本重写（补灾种词/年份）。"""

from __future__ import annotations

import re
from typing import Any


def rewrite_query_text(question: str, result: dict[str, Any]) -> str | None:
    """根据第一轮检索结果改写查询文本。

    参数说明：
        question: 原始查询文本。
        result: 第一轮检索结果字典。
    返回：
        重写后的查询文本；无需重写返回 None。
    """
    chunks = result.get("chunks") or []
    if chunks:
        return None
    # 无命中：补灾种词与年份，增强 BM25 关键词命中。
    parts = [question]
    if "高温" not in question and "温度" in question:
        parts.append("高温")
    if "暴雨" not in question and "降水" in question:
        parts.append("暴雨")
    match = re.search(r"(?<!\d)(20\d{2})\s*年", question)
    if match and "年" not in question[len(question) - 10:]:
        parts.append(match.group(1) + "年")
    rewritten = " ".join(dict.fromkeys(parts))
    return rewritten if rewritten != question else None
