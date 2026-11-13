"""Langfuse 可观测性客户端：进程级单例 + 请求级 observation 上下文。

适配 langfuse SDK 5.x 的 start_observation / start_as_current_observation API。
未配置 key 时所有函数静默返回空操作，不影响现有功能。

用法（B 路线手动埋点）：
    with root_trace_scope(name="supervisor_query", trace_id=request_id) as root:
        with child_trace_scope(name="pg_agent.step_1", as_type="agent",
                               input={"question": question}) as step:
            ...
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable, Iterator

from datetime import date, datetime

from pydantic import BaseModel

from app.core.config import Settings

# 进程级 Langfuse 客户端与启用标志（首次 get_langfuse(settings) 时初始化）。
_client: Any | None = None
_enabled: bool = False

# 请求贯穿 ID：由 HTTP middleware 设置，供 supervisor / 工具 / LLM 埋点读取。
_request_id_var: ContextVar[str] = ContextVar("langfuse_request_id", default="")

# A 路线（LangChain callback 自动埋点）激活标记：Deep Agents 图 invoke 期间置位，
# 用于抑制 B 路线手动埋点，避免同一 LLM / 工具调用被记录两次。
_a_route_active_var: ContextVar[bool] = ContextVar("langfuse_a_route_active", default=False)


def get_langfuse(settings: Settings | None = None) -> Any | None:
    """返回进程级 Langfuse 客户端；未配置 key 时返回 None。

    参数说明：
        settings: 项目配置；首次调用必须传入，之后复用。
    返回：
        langfuse.Langfuse 实例或 None（未启用）。
    """
    global _client, _enabled
    if settings is not None:
        _enabled = bool(settings.langfuse_enabled)
        if _enabled and _client is None:
            from langfuse import Langfuse
            _client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                debug=False,
            )
    return _client if _enabled else None


def set_request_id(request_id: str) -> None:
    """设置当前请求贯穿 ID（HTTP middleware 调用）。"""
    _request_id_var.set(request_id)


def current_request_id() -> str:
    """读取当前请求贯穿 ID；未设置时返回空字符串。"""
    return _request_id_var.get()

@contextmanager
def a_route_scope() -> Iterator[None]:
    """标记 A 路线（LangChain callback）激活期间，抑制 B 路线手动埋点。

    用法：
        with a_route_scope():
            result = graph.invoke(input, config={"callbacks": [handler]})
    """
    token = _a_route_active_var.set(True)
    try:
        yield
    finally:
        _a_route_active_var.reset(token)


def a_route_is_active() -> bool:
    """当前是否处于 A 路线激活期间（供 B 路线埋点去重判断）。"""
    return _a_route_active_var.get()


def _end_safe(obs: Any) -> None:
    """幂等结束 observation，吞掉异常避免影响业务。"""
    if obs is None:
        return
    try:
        obs.end()
    except Exception:
        pass


@contextmanager
def root_trace_scope(
    *,
    name: str,
    trace_id: str | None = None,
    input: Any = None,
    metadata: Any = None,
) -> Iterator[Any]:
    """创建根 observation（trace）并设为当前；退出时自动结束。

    参数说明：
        name: trace 名称（如 supervisor_query）。
        trace_id: 请求贯穿 ID（X-Request-Id）；不作为 trace_id 写入（避免
            SDK 远程父节点问题），而是写入 metadata.request_id 用于关联。
        input: 入参摘要（脱敏后）。
        metadata: 附加元数据（如入口）；request_id 会自动并入。
    返回：
        observation 对象；未启用时返回 None（yield None）。
    """
    client = get_langfuse()
    if client is None:
        yield None
        return
    # 注意：不能传 trace_context 给根 observation。SDK 遇到 trace_context 会创建
    # 一个不导出到 Langfuse 的 NonRecordingSpan 作为父节点，导致根节点悬挂、
    # UI 无法渲染 span 树。根节点应作为真正的根（parent=None），trace_id 由
    # SDK 自动生成，请求贯穿 ID 通过 metadata.request_id 关联。
    request_id = trace_id or current_request_id() or ""
    trace_metadata = dict(metadata or {})
    trace_metadata.setdefault("request_id", request_id)
    with client.start_as_current_observation(
        name=name,
        as_type="agent",
        input=input,
        metadata=trace_metadata,
    ) as obs:
        try:
            yield obs
        finally:
            _end_safe(obs)


@contextmanager
def child_trace_scope(
    *,
    name: str,
    as_type: str = "span",
    input: Any = None,
    **kwargs: Any,
) -> Iterator[Any]:
    """在当前 observation 下创建子 observation 并设为当前；退出时自动结束。

    参数说明：
        name: observation 名称（如 pg_agent.step_1 / pg_find_cases）。
        as_type: observation 类型（agent/span/tool/generation/...）。
        input: 入参摘要（脱敏后）。
        kwargs: 透传给 SDK 的额外参数（如 generation 的 model）。
    返回：
        observation 对象；未启用时返回 None。
    """
    client = get_langfuse()
    if client is None:
        yield None
        return
    with client.start_as_current_observation(
        name=name,
        as_type=as_type,
        input=input,
        **kwargs,
    ) as obs:
        try:
            yield obs
        finally:
            _end_safe(obs)


def update_observation(obs: Any, **kwargs: Any) -> None:
    """安全更新 observation 输出/元数据；obs 为空或异常时静默忽略。

    参数说明：
        obs: observation 对象（可为 None）。
        kwargs: 透传给 obs.update 的字段（如 output、metadata、level）。
    """
    if obs is None:
        return
    try:
        obs.update(**kwargs)
    except Exception:
        pass


def _summarize_value(value: Any) -> Any:
    """递归生成 JSON 安全参数摘要：pydantic 转 dict，长列表/向量只留长度，对象保留类型名。

    参数说明：
        value: 待摘要的任意值（可嵌套 dict/list/pydantic 模型）。
    返回：
        JSON 安全的值或摘要字符串。
    """
    if isinstance(value, BaseModel):
        value = value.model_dump()
    if isinstance(value, list):
        if len(value) > 8:
            return f"list[{len(value)}]"
        return [_summarize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _summarize_value(item) for key, item in value.items()}
    # 日期/时间对象序列化为 ISO 文本，避免工具参数里的日期显示为 "date"。
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return type(value).__name__


def _summarize_params(params: dict[str, Any]) -> dict[str, Any]:
    """生成工具参数摘要：pydantic 模型转 dict，长列表/向量只保留长度，对象保留类型名。

    参数说明：
        params: 工具调用参数（已按形参名解析为 {参数名: 值}）。
    返回：
        JSON 安全的参数摘要字典。
    """
    summary: dict[str, Any] = {}
    for key, value in params.items():
        if key in {"settings", "embedding_client", "retriever", "reranker"}:
            summary[key] = type(value).__name__
        else:
            summary[key] = _summarize_value(value)
    return summary


def traced_tool(name: str, count_key: str = "") -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """工具函数埋点装饰器：创建 tool observation，记录参数摘要与返回计数。

    参数说明：
        name: tool observation 名称（如 pg_find_cases）。
        count_key: 返回字典中代表命中列表的 key（cases/chunks/images）。
    返回：
        Decorator 函数；工具未启用埋点时为透明包装。
    """
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # A 路线激活期间（Deep Agents 图内由 langchain @tool 自动记录），
            # 跳过手动埋点，避免同一工具调用被记录两次。
            if a_route_is_active():
                return fn(*args, **kwargs)
            # 兼容位置参数调用：用函数签名把位置实参按形参名解析后再做摘要，
            # 否则只抓 kwargs 会导致工具参数恒为空（真实 bug）。
            try:
                bound = inspect.signature(fn).bind(*args, **kwargs)
                params = dict(bound.arguments)
            except TypeError:
                params = dict(kwargs)
            with child_trace_scope(
                name=name,
                as_type="tool",
                input={"params": _summarize_params(params)},
            ) as obs:
                try:
                    result = fn(*args, **kwargs)
                except Exception as exc:
                    update_observation(
                        obs,
                        output={"error": f"{type(exc).__name__}: {exc}"},
                        level="ERROR",
                    )
                    raise
                else:
                    hits = len(result.get(count_key) or []) if count_key else None
                    update_observation(
                        obs,
                        output={"hits": hits} if hits is not None else {"ok": True},
                    )
                    return result
        return wrapper
    return decorator


def build_langchain_callback(settings: Settings | None = None) -> Any | None:
    """构建 LangChain → Langfuse 回调处理器（A 路线）。

    参数说明：
        settings: 项目配置；未启用 Langfuse 或未开启 A 路线时返回 None。
    返回：
        langfuse.langchain.CallbackHandler 实例或 None（未启用）。
    """
    client = get_langfuse(settings)
    if client is None:
        return None
    if settings is not None and not settings.langfuse_a_route_enabled:
        return None
    try:
        from langfuse.langchain import CallbackHandler

        # 传入公开密钥，get_client 会按 public_key 命中同一项目的客户端。
        return CallbackHandler(public_key=settings.langfuse_public_key)
    except Exception:
        return None


def set_trace_tags(tags: list[str]) -> None:
    """给当前 trace 根设置 tags（trace 级属性，列表页 Tags 列可见）。

    参数说明：
        tags: 标签字符串列表（如 route:structured_cases、termination:completed）。
    """
    if not tags:
        return
    try:
        from langfuse import propagate_attributes

        # 立即进入并退出：把属性写到"当前 span"（调用时正处于 root 上下文内）。
        with propagate_attributes(tags=tags):
            pass
    except Exception:
        pass


def flush_langfuse() -> None:
    """冲刷 SDK 待发送事件（进程关闭或测试结束时调用）。"""
    client = get_langfuse()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass


__all__ = [
    "get_langfuse",
    "set_request_id",
    "current_request_id",
    "root_trace_scope",
    "child_trace_scope",
    "update_observation",
    "flush_langfuse",
    "traced_tool",
    "build_langchain_callback",
    "set_trace_tags",
    "a_route_scope",
    "a_route_is_active",
]