"""Deep 主 Agent 图级模型流式中间件。

该中间件只接管主 Agent 的模型执行：底层改用 ``stream``/``astream`` 逐块读取，
向图返回完整 ``AIMessage``，同时把最终正文增量交给本轮请求的 emit 回调。
子 Agent 使用独立 middleware 与结构化输出，不经过这里。
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    message_chunk_to_message,
)


# 使用 ContextVar 保存“本轮请求”的 emit 回调。deep_agent 是进程级单例，
# 不能把回调放在中间件实例上，否则并发请求会互相串流。
_STREAM_EMIT: ContextVar[Any | None] = ContextVar(
    "deep_stream_model_emit",
    default=None,
)


def current_stream_emit() -> Any | None:
    """返回当前执行上下文中的回答增量回调；非流式场景返回 None。"""
    return _STREAM_EMIT.get()


@contextmanager
def stream_emit(emit: Any | None) -> Iterator[None]:
    """在指定代码块内绑定回答增量回调，退出时恢复外层上下文。

    参数说明：
        emit: 接收文本增量的回调；None 表示临时关闭流式转发。
    """
    token = _STREAM_EMIT.set(emit)
    try:
        yield
    finally:
        _STREAM_EMIT.reset(token)


class StreamModelMiddleware(AgentMiddleware):
    """把主 Agent 模型调用改为流式，并把最终正文实时转发给 emit。

    参数说明：
        commit_threshold: 正文累计达到该字符数后开始对外提交。先缓存一小段
            可避免工具调用轮夹带引导语时污染最终回答；达到阈值后后续正文
            立即逐块转发。
    """

    def __init__(self, commit_threshold: int = 24) -> None:
        """初始化中间件并校验提交阈值。"""
        super().__init__()
        if commit_threshold <= 0:
            raise ValueError("commit_threshold 必须大于 0")
        self.commit_threshold = commit_threshold

    def wrap_model_call(self, request: ModelRequest, handler: Any) -> ModelResponse:
        """同步图执行路径：deep_agent.invoke() 使用本方法。"""
        emit = current_stream_emit()
        if emit is None or request.response_format is not None:
            return handler(request)

        relay = _StreamRelay(emit=emit, threshold=self.commit_threshold)
        try:
            bound = _bind_request_model(request)
            for chunk in bound.stream(_request_messages(request)):
                relay.add(chunk)
        except Exception:
            return _recover_or_raise(relay, request, handler)

        relay.finish()
        return relay.to_response()

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Any,
    ) -> ModelResponse:
        """异步图执行路径：ainvoke()/astream() 使用本方法。"""
        emit = current_stream_emit()
        if emit is None or request.response_format is not None:
            return await handler(request)

        relay = _StreamRelay(emit=emit, threshold=self.commit_threshold)
        try:
            bound = _bind_request_model(request)
            async for chunk in bound.astream(_request_messages(request)):
                relay.add(chunk)
        except Exception:
            if relay.tool_seen or not relay.committed:
                if not relay.committed and not relay.tool_seen:
                    return await handler(request)
                raise
            return relay.to_response()

        relay.finish()
        return relay.to_response()


def _request_messages(request: ModelRequest) -> list[BaseMessage]:
    """按框架原执行逻辑组装系统消息与对话消息。"""
    if request.system_message:
        return [request.system_message, *request.messages]
    return list(request.messages)


def _bind_request_model(request: ModelRequest) -> Any:
    """复刻框架工具绑定并保留 model_settings，避免流式与非流式参数分叉。"""
    settings = dict(request.model_settings or {})
    if request.tools:
        return request.model.bind_tools(
            request.tools,
            tool_choice=request.tool_choice,
            **settings,
        )
    return request.model.bind(**settings)


def _recover_or_raise(relay: "_StreamRelay", request: ModelRequest, handler: Any) -> ModelResponse:
    """同步流异常时决定安全回退还是返回已生成的最终正文。"""
    if not relay.committed and not relay.tool_seen:
        return handler(request)
    if relay.tool_seen:
        raise
    return relay.to_response()


class _StreamRelay:
    """单次模型调用的流式状态机：缓存、提交、工具轮识别与消息累积。"""

    def __init__(self, emit: Any, threshold: int) -> None:
        """
        参数说明：
            emit: 回答文本增量回调。
            threshold: 首次提交前需要累计的最小字符数。
        """
        self.emit = emit
        self.threshold = threshold
        self.pending: list[str] = []
        self.pending_length = 0
        self.committed = False
        self.tool_seen = False
        self.full_chunk: AIMessageChunk | None = None

    def add(self, chunk: AIMessageChunk) -> None:
        """接收一个模型块，累积完整消息并决定是否实时转发正文。"""
        self.full_chunk = chunk if self.full_chunk is None else self.full_chunk + chunk
        text = _chunk_text(chunk)
        has_tool_call = bool(
            getattr(chunk, "tool_calls", None)
            or getattr(chunk, "tool_call_chunks", None)
        )
        if has_tool_call:
            # 工具轮不属于用户可见的最终回答；尚未提交的正文直接丢弃。
            self.tool_seen = True
            self.pending.clear()
            self.pending_length = 0
            return
        if not text:
            return
        if self.committed:
            self.emit(text)
            return

        self.pending.append(text)
        self.pending_length += len(text)
        if self.pending_length >= self.threshold:
            self._commit_pending()

    def finish(self) -> None:
        """模型流正常结束：短回答也完整提交，工具轮保持静默。"""
        if self.tool_seen:
            return
        if not self.committed:
            self._commit_pending()

    def to_response(self) -> ModelResponse:
        """把累计块归一化为图可消费的完整 AIMessage。"""
        if self.full_chunk is None:
            message = AIMessage(content="")
        else:
            converted = message_chunk_to_message(self.full_chunk)
            message = converted if isinstance(converted, AIMessage) else AIMessage(content="")
        return ModelResponse(result=[message])

    def _commit_pending(self) -> None:
        """一次性提交触发阈值前的缓存正文，并切换为逐块直通模式。"""
        if not self.pending:
            return
        text = "".join(self.pending)
        self.pending.clear()
        self.pending_length = 0
        self.committed = True
        self.emit(text)


def _chunk_text(chunk: AIMessageChunk) -> str:
    """提取字符串正文；多模态内容块不进入文本回答流。"""
    content = chunk.content
    return content if isinstance(content, str) else ""
