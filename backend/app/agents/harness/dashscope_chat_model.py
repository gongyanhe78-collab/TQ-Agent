"""Deep Agents harness 适配：把 DashScope 兼容客户端包装为 langchain BaseChatModel。

支持 function calling（bind_tools + tool_calls），供 Deep Agents / langchain
create_agent 的 ReAct 循环使用；普通问答场景仍由 QuestionAnswerAgent 直接
调用 DashScopeChatClient，不走本模型。
"""

from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool


class DashScopeChatModel(BaseChatModel):
    """把 DashScopeChatClient 包装为 langchain ChatModel（支持工具调用）。

    参数说明：
        client: 现有 DashScopeChatClient 实例。
        bound_tools: 绑定给模型的 langchain tools；由 bind_tools 设置。
    """

    client: Any
    temperature: float = 0.1
    bound_tools: list[Any] | None = None
    model: Optional[str] = None
    # 模型角色：chat（子 Agent/普通对话，读请求级 chat 槽位灰度）或
    # supervisor（主 Agent，读 supervisor 槽位灰度）。默认 chat 保持兼容。
    model_role: str = "chat"

    @property
    def _llm_type(self) -> str:
        """返回模型类型标识（langchain 要求）。"""
        return "dashscope-openai-compatible"

    def bind_tools(
        self,
        tools: list[Any],
        **kwargs: Any,
    ) -> "DashScopeChatModel":
        """绑定工具定义并返回新的模型实例（Deep Agents / create_agent 依赖）。

        参数说明：
            tools: langchain BaseTool 列表。
            kwargs: 兼容 langchain 调用（当前不额外处理）。
        返回：
            携带 bound_tools 的模型副本。
        """
        return self.model_copy(update={"bound_tools": list(tools)})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] | None = None,
        run_manager: Optional[CallbackManagerForLLMRun] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """把 langchain 消息转换为 DashScope 调用并返回结果（支持 tool_calls）。

        参数说明：
            messages: langchain 消息列表（含 ToolMessage 工具结果）。
            stop: 停止词（当前客户端不支持，忽略）。
            run_manager: 回调管理器（当前客户端不支持，忽略）。
        返回：
            ChatResult 单条 AIMessage；模型返回工具调用时携带 tool_calls。
        """
        openai_messages = [_to_openai_message(message) for message in messages]
        tools = None
        if self.bound_tools:
            tools = [convert_to_openai_tool(tool) for tool in self.bound_tools]
        result = self.client.chat(
            messages=openai_messages,
            tools=tools,
            temperature=self.temperature,
            model=self.model,
            role=self.model_role,
        )
        content = result.get("content") or ""
        raw_tool_calls = result.get("tool_calls") or []
        # 把 token usage 放进 llm_output，供 Langfuse callback（A 路线）记录用量/成本。
        # DashScope 兼容模式返回 input_tokens/output_tokens，同时补 OpenAI 标准键
        # （prompt_tokens/completion_tokens），保证 langfuse _parse_usage 都能识别。
        llm_output = {"token_usage": _normalize_usage(result.get("usage") or {})}
        if raw_tool_calls:
            tool_calls = [_parse_tool_call(item) for item in raw_tool_calls]
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=content,
                            tool_calls=tool_calls,
                            additional_kwargs={"tool_calls": raw_tool_calls},
                        )
                    )
                ],
                llm_output=llm_output,
            )
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=content))],
            llm_output=llm_output,
        )


    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] | None = None,
        run_manager: Optional[CallbackManagerForLLMRun] | None = None,
        **kwargs: Any,
    ) -> Any:
        """流式生成：逐块产出文本增量，并累积 tool_calls 片段（A1 真流式）。

        与 _generate 的区别：底层走 client.stream_chat（SSE 增量），
        文本增量通过 ChatGenerationChunk 逐块 yield，tool_calls 以
        tool_call_chunks 形式随块携带，由 langchain 按 index 合并。

        参数说明：
            messages: langchain 消息列表（含 ToolMessage 工具结果）。
            stop: 停止词（当前客户端不支持，忽略）。
            run_manager: 回调管理器；每个文本增量触发 on_llm_new_token。
        返回：
            ChatGenerationChunk 生成器；无内容增量时只产出空块。
        """
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        openai_messages = [_to_openai_message(message) for message in messages]
        tools = None
        if self.bound_tools:
            tools = [convert_to_openai_tool(tool) for tool in self.bound_tools]
        last_usage: dict[str, Any] = {}
        for chunk in self.client.stream_chat(
            messages=openai_messages,
            tools=tools,
            temperature=self.temperature,
            model=self.model,
            role=self.model_role,
        ):
            content = str(chunk.get("content") or "")
            tool_call_deltas = chunk.get("tool_calls") or []
            chunk_usage = chunk.get("usage") or {}
            if chunk_usage:
                last_usage = _normalize_usage(chunk_usage)
            if run_manager and content:
                run_manager.on_llm_new_token(content)
            message_kwargs: dict[str, Any] = {"content": content}
            tool_call_chunks = [
                _to_tool_call_chunk(item) for item in tool_call_deltas
            ]
            if tool_call_chunks:
                message_kwargs["tool_call_chunks"] = tool_call_chunks
            if tool_call_deltas:
                message_kwargs["additional_kwargs"] = {"tool_calls": tool_call_deltas}
            yield ChatGenerationChunk(message=AIMessageChunk(**message_kwargs))
        # 流式末块 usage 兜底：以空块携带 generation_info.usage_metadata 收尾，
        # langchain 合并后 Langfuse 流式路径（_parse_usage）即可记录真实 token 用量。
        if last_usage:
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", chunk_position="last"),
                generation_info={"usage_metadata": last_usage},
            )


def _to_openai_message(message: BaseMessage) -> dict[str, Any]:
    """把 langchain 消息转换为 OpenAI 兼容字典。

    参数说明：
        message: langchain 消息实例。
    返回：
        OpenAI 格式消息字典。
    """
    content = _stringify_content(message.content)
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": content}
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": content}
    if isinstance(message, ToolMessage):
        return {
            "role": "tool",
            "tool_call_id": str(message.tool_call_id or ""),
            "content": content,
        }
    if isinstance(message, AIMessage):
        message_dict: dict[str, Any] = {"role": "assistant", "content": content}
        if getattr(message, "tool_calls", None):
            message_dict["tool_calls"] = [
                {
                    "id": str(tool_call.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(tool_call.get("name") or ""),
                        "arguments": json.dumps(
                            tool_call.get("args") or {},
                            ensure_ascii=False,
                        ),
                    },
                }
                for tool_call in message.tool_calls
            ]
        return message_dict
    return {"role": "user", "content": content}


def _to_tool_call_chunk(item: dict[str, Any]) -> dict[str, Any]:
    """把 OpenAI 流式 tool_call 增量转换为 langchain ToolCallChunk 字典。

    参数说明：
        item: OpenAI delta.tool_calls 中的单个片段。
    返回：
        {"name", "args", "id", "index"} 结构；缺省字段补空。
    """
    function = item.get("function") or {}
    return {
        "name": str(function.get("name") or ""),
        "args": str(function.get("arguments") or ""),
        "id": str(item.get("id") or ""),
        "index": int(item.get("index") or 0),
    }


def _parse_tool_call(item: dict[str, Any]) -> dict[str, Any]:
    """把 OpenAI 原始 tool_call 转换为 langchain ToolCall 字典。

    参数说明：
        item: OpenAI tool_call 原始字典。
    返回：
        {"name", "args", "id"} 结构。
    """
    function = item.get("function") or {}
    name = str(function.get("name") or "")
    arguments = function.get("arguments") or "{}"
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError):
        args = {}
    if not isinstance(args, dict):
        args = {}
    return {
        "name": name,
        "args": args,
        "id": str(item.get("id") or ""),
    }


def _normalize_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """归一化 token usage：同时保留 DashScope 与 OpenAI 命名键。

    参数说明：
        usage: 模型返回的 usage 字典（如 input_tokens/output_tokens/total_tokens）。
    返回：
        同时含 input/output/total 与 prompt/completion/total 两套键的字典；
        键缺失时按另一套键补齐，保证 Langfuse 各版本都能解析。
    """
    normalized = dict(usage or {})
    input_tokens = (
        normalized.get("input_tokens")
        or normalized.get("prompt_tokens")
        or 0
    )
    output_tokens = (
        normalized.get("output_tokens")
        or normalized.get("completion_tokens")
        or 0
    )
    total_tokens = (
        normalized.get("total_tokens")
        or (int(input_tokens or 0) + int(output_tokens or 0))
        or 0
    )
    normalized.setdefault("input_tokens", int(input_tokens or 0))
    normalized.setdefault("output_tokens", int(output_tokens or 0))
    normalized.setdefault("total_tokens", int(total_tokens or 0))
    normalized.setdefault("prompt_tokens", int(input_tokens or 0))
    normalized.setdefault("completion_tokens", int(output_tokens or 0))
    return normalized


def _stringify_content(content: Any) -> str:
    """把 langchain 消息内容转为纯文本。

    参数说明：
        content: langchain 消息内容（字符串或内容块列表）。
    返回：
        拼接后的纯文本。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text") or block.get("content") or ""))
            else:
                parts.append(str(block))
        return "\n".join(part for part in parts if part)
    return str(content or "")
