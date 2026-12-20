"""无外部依赖、标签有界的 Prometheus 文本指标注册表。"""

from __future__ import annotations

import math
import threading
from collections import Counter
from typing import Any


_LOCK = threading.RLock()
_REQUESTS: Counter[tuple[str, str, str]] = Counter()
_DURATIONS: dict[str, dict[str, Any]] = {}
_ROUTES: Counter[str] = Counter()
_MODEL_CALLS: Counter[str] = Counter()
_MODEL_VARIANTS: Counter[tuple[str, str]] = Counter()
_MODEL_TOKENS: Counter[tuple[str, str]] = Counter()
_FALLBACKS: Counter[tuple[str, str]] = Counter()
_BUDGET_TERMINATIONS: Counter[str] = Counter()
_MEMORY_HITS: Counter[str] = Counter()
_RATE_LIMIT_REJECTS: Counter[str] = Counter()
_COST_QUOTA_REJECTS: Counter[str] = Counter()
_CIRCUIT_OPEN: Counter[str] = Counter()
_CONTENT_BLOCKED: Counter[str] = Counter()
_DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)
_MODEL_STATUS: Counter[tuple[str, str, str]] = Counter()
_TOOL_CALLS: Counter[tuple[str, str]] = Counter()
_SSE_STREAMS: Counter[str] = Counter()
_USAGE_WRITTEN: int = 0
_USAGE_WRITE_FAILURES: int = 0
_USAGE_DROPPED: Counter[str] = Counter()
_USAGE_TOKEN_SOURCE: Counter[tuple[str, str]] = Counter()
_COST_THRESHOLDS: Counter[tuple[str, str]] = Counter()
# 直方图：{(name, 标签元组): {"count": int, "sum": float, "buckets": [int]}}
_HISTOGRAMS: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = {}
# 瞬时值：{(name, 标签元组): float}
_GAUGES: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
_MODEL_DURATION_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0)
_TTFT_BUCKETS = (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0, 20.0, 30.0, 45.0, 60.0)
_STAGE_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)


def reset_metrics() -> None:
    """清空所有指标（测试与进程重置使用）。"""
    with _LOCK:
        _REQUESTS.clear()
        _DURATIONS.clear()
        _ROUTES.clear()
        _MODEL_CALLS.clear()
        _MODEL_VARIANTS.clear()
        _MODEL_TOKENS.clear()
        _FALLBACKS.clear()
        _BUDGET_TERMINATIONS.clear()
        _MEMORY_HITS.clear()
        _RATE_LIMIT_REJECTS.clear()
        _COST_QUOTA_REJECTS.clear()
        _CIRCUIT_OPEN.clear()
        _CONTENT_BLOCKED.clear()
        _MODEL_STATUS.clear()
        _TOOL_CALLS.clear()
        _SSE_STREAMS.clear()
        _USAGE_WRITTEN = 0
        _USAGE_WRITE_FAILURES = 0
        _USAGE_DROPPED.clear()
        _USAGE_TOKEN_SOURCE.clear()
        _COST_THRESHOLDS.clear()
        _HISTOGRAMS.clear()
        _GAUGES.clear()


def record_request(method: str, route: str, status_code: int, duration: float) -> None:
    """记录 HTTP 请求数量、状态类别与耗时直方图。"""
    method_label = _normalize_method(method)
    route_label = _normalize_route(route)
    status_label = _normalize_status(status_code)
    try:
        duration_value = float(duration)
    except (TypeError, ValueError):
        duration_value = 0.0
    if not math.isfinite(duration_value) or duration_value < 0:
        duration_value = 0.0
    with _LOCK:
        _REQUESTS[(method_label, route_label, status_label)] += 1
        stats = _DURATIONS.setdefault(
            route_label,
            {
                "count": 0,
                "sum": 0.0,
                "buckets": [0] * len(_DURATION_BUCKETS),
            },
        )
        stats["count"] += 1
        stats["sum"] += duration_value
        for index, boundary in enumerate(_DURATION_BUCKETS):
            if duration_value <= boundary:
                stats["buckets"][index] += 1


def record_route(route: str) -> None:
    """记录一次 Agent 业务路由。"""
    with _LOCK:
        _ROUTES[_normalize_route(route)] += 1


def record_model_call(
    kind: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    """记录模型调用和可选 token 用量。"""
    kind_label = _normalize_model_kind(kind)
    with _LOCK:
        _MODEL_CALLS[kind_label] += 1
        if input_tokens:
            _MODEL_TOKENS[(kind_label, "input")] += max(0, int(input_tokens))
        if output_tokens:
            _MODEL_TOKENS[(kind_label, "output")] += max(0, int(output_tokens))



def record_model_variant(kind: str, model: str) -> None:
    """记录一次按模型名/变体划分的调用数（供 Grafana 按 model_variant 过滤对比）。"""
    kind_label = _normalize_model_kind(kind)
    model_label = _safe_label(model) or "unknown"
    with _LOCK:
        _MODEL_VARIANTS[(kind_label, model_label)] += 1

def record_fallback(kind: str, reason: str = "other") -> None:
    """记录一次降级或回退。"""
    with _LOCK:
        _FALLBACKS[(_normalize_route(kind), _safe_label(reason))] += 1


def record_budget_termination(reason: str) -> None:
    """记录预算终止原因。"""
    with _LOCK:
        _BUDGET_TERMINATIONS[_safe_label(reason)] += 1


def record_memory_hit(hit: bool) -> None:
    """记录一次长期记忆画像缓存命中/未命中。"""
    with _LOCK:
        _MEMORY_HITS["hit" if hit else "miss"] += 1


def record_rate_limit_reject(reason: str = "other") -> None:
    """记录一次限流拒绝。"""
    with _LOCK:
        _RATE_LIMIT_REJECTS[_safe_label(reason)] += 1


def record_cost_quota_reject(reason: str = "other") -> None:
    """记录一次成本配额拒绝。"""
    with _LOCK:
        _COST_QUOTA_REJECTS[_safe_label(reason)] += 1


def record_circuit_open(name: str = "other") -> None:
    """记录一次外部依赖熔断打开。"""
    with _LOCK:
        _CIRCUIT_OPEN[_safe_label(name)] += 1


def record_content_blocked(stage: str = "input") -> None:
    """记录一次内容安全拦截（input/output）。"""
    with _LOCK:
        _CONTENT_BLOCKED[_safe_label(stage)] += 1


def record_model_status(kind: str, model: str, status: str) -> None:
    """记录一次模型调用结果（成功/失败/超时/取消）。"""
    kind_label = _normalize_model_kind(kind)
    model_label = _normalize_model(model)
    status_label = _safe_label(status) if status in {
        "success", "error", "timeout", "cancelled",
    } else "other"
    with _LOCK:
        _MODEL_STATUS[(kind_label, model_label, status_label)] += 1


def record_model_duration(kind: str, model: str, duration: float) -> None:
    """记录模型调用耗时直方图。"""
    _record_histogram(
        "app_model_call_duration_seconds",
        (("kind", _normalize_model_kind(kind)), ("model", _normalize_model(model))),
        duration,
        _MODEL_DURATION_BUCKETS,
    )


def record_tool_call(tool: str, status: str, duration: float | None = None) -> None:
    """记录工具/MCP 调用结果与耗时。"""
    tool_label = _normalize_tool(tool)
    status_label = _safe_label(status) if status in {
        "success", "error", "timeout", "cancelled",
    } else "other"
    with _LOCK:
        _TOOL_CALLS[(tool_label, status_label)] += 1
    if duration is not None:
        _record_histogram(
            "app_tool_call_duration_seconds",
            (("tool", tool_label),),
            duration,
            _STAGE_BUCKETS,
        )


def record_ttft(duration: float) -> None:
    """记录首个用户可见 delta 的耗时。"""
    _record_histogram(
        "app_time_to_first_token_seconds",
        (),
        duration,
        _TTFT_BUCKETS,
    )


def record_answer_duration(stream: bool, outcome: str, duration: float) -> None:
    """记录完整回答耗时。"""
    outcome_label = _safe_label(outcome) if outcome in {
        "success", "error", "cancelled",
    } else "other"
    _record_histogram(
        "app_answer_duration_seconds",
        (
            ("stream", "true" if stream else "false"),
            ("outcome", outcome_label),
        ),
        duration,
        _DURATION_BUCKETS,
    )


def record_stage_duration(stage: str, duration: float) -> None:
    """记录执行阶段耗时（认证/守卫/检索/模型/工具/合成等）。"""
    _record_histogram(
        "app_stage_duration_seconds",
        (("stage", _normalize_stage(stage)),),
        duration,
        _STAGE_BUCKETS,
    )


def record_sse_stream(outcome: str) -> None:
    """记录 SSE 流结束状态。"""
    with _LOCK:
        _SSE_STREAMS[_safe_label(outcome)] += 1


def record_sse_disconnect() -> None:
    """记录 SSE 客户端断开次数。"""
    with _LOCK:
        _SSE_STREAMS["disconnect"] += 1


def record_usage_written(count: int) -> None:
    """记录成功写入 PostgreSQL 的成本事件数。"""
    global _USAGE_WRITTEN
    with _LOCK:
        _USAGE_WRITTEN += max(0, int(count or 0))


def record_usage_write_failure() -> None:
    """记录成本事件写入失败次数。"""
    global _USAGE_WRITE_FAILURES
    with _LOCK:
        _USAGE_WRITE_FAILURES += 1


def record_usage_drop(reason: str = "other") -> None:
    """记录成本事件丢弃次数。"""
    with _LOCK:
        _USAGE_DROPPED[_safe_label(reason)] += 1


def record_usage_token_source(source: str, kind: str) -> None:
    """记录用量来源分布（provider/estimate/unknown）。"""
    with _LOCK:
        _USAGE_TOKEN_SOURCE[(_safe_label(source), _normalize_model_kind(kind))] += 1


def record_cost_threshold(threshold: int, action: str) -> None:
    """记录 80%/100% 配额阈值事件。"""
    with _LOCK:
        _COST_THRESHOLDS[
            (str(int(threshold)), _safe_label(action))
        ] += 1


def set_work_queue_depth(queue: str, depth: int) -> None:
    """更新后台队列深度 gauge。"""
    set_gauge("app_work_queue_depth", (("queue", _safe_label(queue)),), depth)


def set_work_queue_oldest_age(queue: str, seconds: float) -> None:
    """更新后台队列最老任务等待时间 gauge。"""
    set_gauge("app_work_queue_oldest_age_seconds", (("queue", _safe_label(queue)),), seconds)


def _record_histogram(
    name: str,
    labels: tuple[tuple[str, str], ...],
    value: float,
    buckets: tuple[float, ...],
) -> None:
    """按固定桶记录直方图样本（进程内注册表）。"""
    try:
        duration = float(value)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0
    key = (name, labels)
    with _LOCK:
        stats = _HISTOGRAMS.setdefault(
            key,
            {
                "count": 0,
                "sum": 0.0,
                "buckets": [0] * len(buckets),
                "le": list(buckets),
            },
        )
        stats["count"] += 1
        stats["sum"] += duration
        for index, boundary in enumerate(buckets):
            if duration <= boundary:
                stats["buckets"][index] += 1


def set_gauge(name: str, labels: tuple[tuple[str, str], ...], value: float) -> None:
    """覆盖式更新瞬时值 gauge。"""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 0.0
    if not math.isfinite(numeric):
        numeric = 0.0
    with _LOCK:
        _GAUGES[(name, labels)] = numeric


def render_metrics() -> str:
    """渲染 Prometheus exposition 文本。"""
    with _LOCK:
        lines: list[str] = []
        lines.extend(_render_counter(
            "app_requests_total",
            "HTTP 请求总数",
            ("method", "route", "status"),
            _REQUESTS,
        ))
        lines.extend(_render_durations())
        lines.extend(_render_counter(
            "app_agent_routes_total",
            "Agent 业务路由总数",
            ("route",),
            _ROUTES,
        ))
        lines.extend(_render_counter(
            "app_model_calls_total",
            "模型调用总数",
            ("kind",),
            _MODEL_CALLS,
        ))
        lines.extend(_render_counter(
            "app_model_variant_calls_total",
            "按模型/变体划分的调用总数（灰度对比）",
            ("kind", "model"),
            _MODEL_VARIANTS,
        ))
        lines.extend(_render_counter(
            "app_model_tokens_total",
            "模型 token 总数",
            ("kind", "direction"),
            _MODEL_TOKENS,
        ))
        lines.extend(_render_counter(
            "app_fallbacks_total",
            "降级回退总数",
            ("kind", "reason"),
            _FALLBACKS,
        ))
        lines.extend(_render_counter(
            "app_budget_terminations_total",
            "预算终止总数",
            ("reason",),
            _BUDGET_TERMINATIONS,
        ))
        lines.extend(_render_counter(
            "app_memory_hits_total",
            "长期记忆画像缓存命中/未命中总数",
            ("result",),
            _MEMORY_HITS,
        ))
        lines.extend(_render_counter(
            "app_rate_limit_rejects_total",
            "限流拒绝总数",
            ("reason",),
            _RATE_LIMIT_REJECTS,
        ))
        lines.extend(_render_counter(
            "app_cost_quota_rejects_total",
            "成本配额拒绝总数",
            ("reason",),
            _COST_QUOTA_REJECTS,
        ))
        lines.extend(_render_counter(
            "app_circuit_open_total",
            "外部依赖熔断打开总数",
            ("name",),
            _CIRCUIT_OPEN,
        ))
        lines.extend(_render_counter(
            "app_content_blocked_total",
            "内容安全拦截总数",
            ("stage",),
            _CONTENT_BLOCKED,
        ))
        lines.extend(_render_counter(
            "app_model_call_status_total",
            "模型调用结果总数",
            ("kind", "model", "status"),
            _MODEL_STATUS,
        ))
        lines.extend(_render_counter(
            "app_tool_calls_total",
            "工具调用结果总数",
            ("tool", "status"),
            _TOOL_CALLS,
        ))
        lines.extend(_render_counter(
            "app_sse_streams_total",
            "SSE 流结束状态总数",
            ("outcome",),
            _SSE_STREAMS,
        ))
        lines.extend(_render_counter(
            "app_usage_events_written_total",
            "成本事件成功写入总数",
            (),
            {("",): _USAGE_WRITTEN},
        ))
        lines.extend(_render_counter(
            "app_usage_write_failures_total",
            "成本事件写入失败总数",
            (),
            {("",): _USAGE_WRITE_FAILURES},
        ))
        lines.extend(_render_counter(
            "app_usage_events_dropped_total",
            "成本事件丢弃总数",
            ("reason",),
            _USAGE_DROPPED,
        ))
        lines.extend(_render_counter(
            "app_usage_token_source_total",
            "用量来源分布",
            ("source", "kind"),
            _USAGE_TOKEN_SOURCE,
        ))
        lines.extend(_render_counter(
            "app_cost_quota_threshold_total",
            "配额阈值事件总数",
            ("threshold", "action"),
            _COST_THRESHOLDS,
        ))
        lines.extend(_render_histograms())
        lines.extend(_render_gauges())
        return "\n".join(lines) + "\n"


def _render_counter(
    name: str,
    help_text: str,
    labels: tuple[str, ...],
    values: Counter[Any],
) -> list[str]:
    """渲染固定标签 Counter；无样本时仅输出元数据。"""
    lines = [f"# HELP {name} {help_text}", f"# TYPE {name} counter"]
    for key, value in sorted(values.items(), key=lambda item: str(item[0])):
        key_values = key if isinstance(key, tuple) else (key,)
        label_text = ",".join(
            f'{label}="{key_value}"'
            for label, key_value in zip(labels, key_values, strict=False)
        )
        lines.append(f"{name}{{{label_text}}} {float(value)}")
    return lines


def _render_histograms() -> list[str]:
    """渲染通用直方图指标（含 bucket/sum/count）。"""
    lines: list[str] = []
    for (name, labels), stats in sorted(_HISTOGRAMS.items()):
        lines.append(f"# HELP {name} {name} 直方图")
        lines.append(f"# TYPE {name} histogram")
        label_text = _labels_text(labels)
        for boundary, count in zip(stats["le"], stats["buckets"], strict=False):
            # 桶边界与实际写入时保持一致，避免不同直方图桶长度不一致导致边界错位。
            lines.append(
                f"{name}_bucket{{{label_text},le=\"{boundary}\"}} {count}"
            )
        lines.append(f"{name}_bucket{{{label_text},le=\"+Inf\"}} {stats['count']}")
        lines.append(f"{name}_sum{{{label_text}}} {stats['sum']}")
        lines.append(f"{name}_count{{{label_text}}} {stats['count']}")
    return lines


def _render_gauges() -> list[str]:
    """渲染瞬时值 gauge 指标。"""
    lines: list[str] = []
    for (name, labels), value in sorted(_GAUGES.items()):
        lines.append(f"# HELP {name} {name} gauge")
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name}{{{_labels_text(labels)}}} {value}")
    return lines


def _labels_text(labels: tuple[tuple[str, str], ...]) -> str:
    """把标签元组渲染为 Prometheus 标签文本。"""
    return ",".join(
        f'{label}="{_safe_label(value)}"'
        for label, value in labels
    )


def _render_durations() -> list[str]:
    """渲染固定桶边界的请求耗时直方图。"""
    lines = [
        "# HELP app_request_duration_seconds 请求耗时秒",
        "# TYPE app_request_duration_seconds histogram",
    ]
    for route, stats in sorted(_DURATIONS.items()):
        for boundary, count in zip(
            _DURATION_BUCKETS,
            stats["buckets"],
            strict=False,
        ):
            lines.append(
                "app_request_duration_seconds_bucket"
                f'{{route="{route}",le="{boundary}"}} {count}'
            )
        lines.append(
            "app_request_duration_seconds_bucket"
            f'{{route="{route}",le="+Inf"}} {stats["count"]}'
        )
        lines.append(
            f'app_request_duration_seconds_sum{{route="{route}"}} {stats["sum"]}'
        )
        lines.append(
            f'app_request_duration_seconds_count{{route="{route}"}} {stats["count"]}'
        )
    return lines


def _normalize_route(value: object) -> str:
    """把路径或业务路由映射为固定枚举。"""
    raw = str(value or "").strip()
    aliases = {
        "/api/query": "query_document",
        "/api/query/stream": "query_stream",
        "/api/auth/login": "auth",
        "/api/auth/register": "auth",
        "/metrics": "metrics",
        "/health": "health",
    }
    if raw in aliases:
        return aliases[raw]
    if raw in {
        "query_document", "query_stream", "agent_loop", "hybrid",
        "structured_cases", "similar_cases", "general_chat",
        "general_chat_upgraded", "duplicate", "cancelled", "degraded",
          "ab_A", "ab_B",
        "auth", "sessions", "memory", "metrics", "health", "other",
    }:
        return raw
    if raw.startswith("/api/sessions"):
        return "sessions"
    if raw.startswith("/api/memories"):
        return "memory"
    if raw.startswith("/api/auth"):
        return "auth"
    return "other"


def _normalize_method(value: object) -> str:
    """把 HTTP 方法映射为固定枚举。"""
    method = str(value or "").upper()
    return method if method in {
        "GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD",
    } else "OTHER"


def _normalize_status(value: object) -> str:
    """把状态码压缩为 1xx~5xx。"""
    try:
        status = int(value)
    except (TypeError, ValueError):
        return "unknown"
    return f"{status // 100}xx" if 100 <= status <= 599 else "unknown"


def _normalize_model_kind(value: object) -> str:
    """把模型类型映射为固定枚举。"""
    kind = str(value or "").lower()
    return kind if kind in {"chat", "supervisor", "embedding", "rerank", "intent", "other"} else "other"


def _normalize_model(value: object) -> str:
    """把模型名归一化为有界标签；过长/非法归为 other。"""
    label = _safe_label(value)
    return label if len(label) <= 32 else "other"


def _normalize_tool(value: object) -> str:
    """把工具名归一化为有界标签。"""
    return _safe_label(value)


def _normalize_stage(value: object) -> str:
    """把执行阶段归一化为固定枚举。"""
    stage = str(value or "").strip().lower().replace("-", "_")
    allowed = {
        "auth", "guard", "routing", "retrieval", "rerank", "evidence",
        "planning", "synthesis", "tool", "model", "persistence", "sse",
        "memory", "other",
    }
    return stage if stage in allowed else "other"


def _safe_label(value: object) -> str:
    """把原因字段限制为字母数字和下划线，避免无界标签。"""
    text = str(value or "other").strip().lower().replace("-", "_")
    return "".join(char for char in text if char.isalnum() or char == "_")[:48] or "other"


__all__ = [
    "record_answer_duration",
    "record_budget_termination",
    "record_circuit_open",
    "record_content_blocked",
    "record_cost_threshold",
    "record_cost_quota_reject",
    "record_fallback",
    "record_model_duration",
    "record_model_status",
    "record_model_call",
    "record_request",
    "record_memory_hit",
    "record_rate_limit_reject",
    "record_sse_disconnect",
    "record_sse_stream",
    "record_stage_duration",
    "record_tool_call",
    "record_ttft",
    "record_usage_drop",
    "record_usage_token_source",
    "record_usage_write_failure",
    "record_usage_written",
    "set_gauge",
    "set_work_queue_depth",
    "set_work_queue_oldest_age",
    "record_route",
    "render_metrics",
    "reset_metrics",
]
