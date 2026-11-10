"""图片类型人工抽检优先级。"""

from __future__ import annotations


def image_type_review_priority(caption: str) -> str:
    """判断图片类型判定的置信层级。

    参数说明：
        caption: 图注文本。
    返回：
        high / medium / low；low 表示模式、预报检验等需要人工复核。
    """
    text = caption or ""
    if any(
        keyword in text
        for keyword in (
            "模式",
            "预报",
            "TS",
            "准确率",
            "水汽",
            "散度",
            "风廓线",
            "云相态",
            "可降水",
        )
    ):
        return "low"
    if any(keyword in text for keyword in ("环流", "形势", "海平面气压")):
        return "medium"
    return "high"
