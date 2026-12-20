"""DashScope 聊天客户端的响应解析、SSE 增量解析、指标记录与熔断装饰器。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import wraps
from typing import TYPE_CHECKING, Any

from app.observability.metrics import (
    record_model_call,
    record_model_duration,
    record_model_status,
)
from app.services.cost.collector import current_usage_collector

if TYPE_CHECKING:
    from app.services.model_client.chat import DashScopeChatClient


def _breaker_track(fn: Any) -> Any:
    """非流式模型调用熔断计数：成功清零连续失败、异常记失败后重抛。

    参数说明：
        fn: DashScopeChatClient 的模型调用方法。
    返回：
        包装后的方法；客户端未注入熔断器时行为不变。
    """

    @wraps(fn)
    def wrapper(self: "DashScopeChatClient", *args: Any, **kwargs: Any) -> Any:
        breaker = getattr(self, "breaker", None)
        try:
            result = fn(self, *args, **kwargs)
        except Exception:
            if breaker is not None:
                breaker.record_failure("dashscope")
            raise
        if breaker is not None:
            breaker.record_success("dashscope")
        return result

    return wrapper


def _breaker_track_stream(fn: Any) -> Any:
    """流式模型调用熔断计数：迭代期间异常记失败，正常耗尽记成功。

    参数说明：
        fn: DashScopeChatClient 的流式模型调用方法。
    返回：
        包装后的生成器方法；客户端未注入熔断器时行为不变。
    """

    @wraps(fn)
    def wrapper(self: "DashScopeChatClient", *args: Any, **kwargs: Any) -> Iterator[Any]:
        gen = fn(self, *args, **kwargs)
        breaker = getattr(self, "breaker", None)

        def wrapped() -> Iterator[Any]:
            try:
                for item in gen:
                    yield item
            except Exception:
                if breaker is not None:
                    breaker.record_failure("dashscope")
                raise
            if breaker is not None:
                breaker.record_success("dashscope")

        return wrapped()

    return wrapper


def _extract_chat_result(payload: dict[str, Any]) -> tuple[str, list[Any], dict[str, Any]]:
    """从 OpenAI 兼容响应中提取 (content, tool_calls, usage)。

    参数说明：
        payload: chat 接口响应 JSON。
    返回：
        (正文文本, 原始 tool_calls 列表, usage 字典)；无 choices 时正文为空串、列表为空。
    """
    usage = payload.get("usage") or {}
    choices = payload.get("choices") or []
    if not choices:
        return "", [], usage
    message = choices[0].get("message") or {}
    tool_calls = message.get("tool_calls") or []
    return str(message.get("content") or ""), tool_calls, usage


def _record_chat_metrics(
    usage: dict[str, Any] | None,
    *,
    model: str = "",
    kind: str = "chat",
    duration_seconds: float = 0.0,
    status: str = "success",
) -> None:
    """记录模型调用指标、状态/耗时直方图并写入请求级用量采集器（T08）。"""
    values = usage or {}
    input_tokens = int(
        values.get("input_tokens")
        or values.get("prompt_tokens")
        or 0
    )
    output_tokens = int(
        values.get("output_tokens")
        or values.get("completion_tokens")
        or 0
    )
    record_model_call(
        kind,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    record_model_status(kind, model, status)
    record_model_duration(kind, model, duration_seconds)
    collector = current_usage_collector()
    if collector is not None:
        collector.record(
            model=model,
            kind=kind,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            token_source=(
                "provider"
                if (input_tokens or output_tokens)
                else "unknown"
            ),
            duration_seconds=duration_seconds,
            status=status,
        )


def parse_sse_delta(raw_line: bytes | str) -> str:
    """从 OpenAI 兼容 SSE 行中解析回答增量。

    参数说明：
        raw_line: 原始 SSE 行，可为 bytes 或 str。
    返回：
        文本增量；注释、空行、[DONE] 或异常结构返回空字符串。
    """
    if isinstance(raw_line, bytes):
        line = raw_line.decode("utf-8", errors="replace").strip()
    else:
        line = str(raw_line).strip()
    if not line.startswith("data:"):
        return ""
    payload_text = line[5:].strip()
    if not payload_text or payload_text == "[DONE]":
        return ""
    try:
        payload: dict[str, Any] = json.loads(payload_text)
    except json.JSONDecodeError:
        return ""
    choices = payload.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return str(content or "")

def parse_sse_chunk(raw_line: bytes | str) -> dict[str, Any] | None:
    """从 OpenAI 兼容 SSE 行中解析流式增量块（含文本与 tool_calls 片段）。

    参数说明：
        raw_line: 原始 SSE 行，可为 bytes 或 str。
    返回：
        {"content": 文本增量, "tool_calls": 工具调用片段列表或 None,
         "usage": 用量或 None, "finish_reason": 结束原因或 None}；
        注释、空行、[DONE] 或异常结构返回 None。
    """
    if isinstance(raw_line, bytes):
        line = raw_line.decode("utf-8", errors="replace").strip()
    else:
        line = str(raw_line).strip()
    if not line.startswith("data:"):
        return None
    payload_text = line[5:].strip()
    if not payload_text or payload_text == "[DONE]":
        return None
    try:
        payload: dict[str, Any] = json.loads(payload_text)
    except json.JSONDecodeError:
        return None
    choices = payload.get("choices") or []
    if not choices:
        return {"content": "", "tool_calls": None, "usage": None, "finish_reason": None}
    delta = choices[0].get("delta") or {}
    return {
        "content": str(delta.get("content") or ""),
        "tool_calls": delta.get("tool_calls"),
        "usage": payload.get("usage"),
        "finish_reason": choices[0].get("finish_reason"),
    }
