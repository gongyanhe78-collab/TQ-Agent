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


def _safe_label(value: object) -> str:
    """把原因字段限制为字母数字和下划线，避免无界标签。"""
    text = str(value or "other").strip().lower().replace("-", "_")
    return "".join(char for char in text if char.isalnum() or char == "_")[:48] or "other"


__all__ = [
    "record_budget_termination",
    "record_circuit_open",
    "record_content_blocked",
    "record_cost_quota_reject",
    "record_fallback",
    "record_model_call",
    "record_request",
    "record_memory_hit",
    "record_rate_limit_reject",
    "record_route",
    "render_metrics",
    "reset_metrics",
]
