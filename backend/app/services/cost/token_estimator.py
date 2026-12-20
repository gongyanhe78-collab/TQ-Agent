"""T08 token 估算：模型未返回 usage 时按字符长度近似估算。"""

from __future__ import annotations


def estimate_tokens(text: str) -> int:
    """按字符长度估算 token 数（中文约 1 token/字符，英文约 4 字符/token）。

    参数说明：
        text: 原始文本。
    返回：
        估算 token 数（至少 0）。
    """
    value = str(text or "")
    if not value:
        return 0
    # 中文/全角字符按 1 token，其余按 4 字符折 1 token。
    cjk = sum(1 for ch in value if ord(ch) > 0x2E7F)
    others = len(value) - cjk
    return max(0, cjk + others // 4)


def estimate_usage(
    question: str,
    answer: str,
    context_text: str = "",
) -> tuple[int, int]:
    """估算一次问答的输入/输出 token。

    参数说明：
        question: 用户问题。
        answer: 模型回答正文。
        context_text: 检索上下文摘要（可为空）。
    返回：
        (input_tokens, output_tokens)。
    """
    input_tokens = estimate_tokens(question) + estimate_tokens(context_text)
    output_tokens = estimate_tokens(answer)
    return input_tokens, output_tokens


__all__ = ["estimate_tokens", "estimate_usage"]
