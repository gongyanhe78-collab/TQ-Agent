"""T08 模型定价：从 JSON 价格配置估算单次调用的费用（元）。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from app.observability.metrics import record_usage_token_source

_PRICING_PATH = Path(__file__).resolve().parent / "model_pricing.json"
_LOCK = threading.Lock()
_CACHE: dict[str, Any] | None = None


def _kind_default(kind: str) -> dict[str, float]:
    """按调用类型返回默认价格（无默认时按 chat 处理）。"""
    defaults = {
        "chat": {"input_price_per_million": 0.8, "output_price_per_million": 2.0},
        "embedding": {"input_price_per_million": 0.7, "output_price_per_million": 0.0},
        "rerank": {"input_price_per_million": 1.0, "output_price_per_million": 0.0},
    }
    return defaults.get(kind, defaults["chat"])


def load_pricing(path: Path | str | None = None) -> dict[str, Any]:
    """加载价格配置（进程内缓存，失败时返回空结构）。

    参数说明：
        path: 价格 JSON 路径；为空时使用模块内置 model_pricing.json。
    返回：
        价格配置字典；缺失/解析失败时返回 {"models": {}, "defaults": {}}。
    """
    global _CACHE
    resolved = Path(path) if path else _PRICING_PATH
    with _LOCK:
        if _CACHE is not None and not path:
            return _CACHE
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"models": {}, "defaults": {}}
        if not path:
            _CACHE = data
        return data


def _normalize_model_key(model: str) -> str:
    """把模型名归一化用于价格匹配（小写、去版本点）。"""
    return str(model or "").strip().lower().replace(" ", "")


def price_for(model: str, kind: str = "chat") -> dict[str, float] | None:
    """返回某模型在某调用类型下的单价（元/百万 token）。

    参数说明：
        model: 模型名；精确匹配或包含匹配（如 qwen-plus 命中 qwen-plus）。
        kind: 调用类型（chat/embedding/rerank/other）。
    返回：
        {"input_price_per_million": .., "output_price_per_million": ..} 或 None。
    """
    data = load_pricing()
    models = data.get("models") or {}
    normalized = _normalize_model_key(model)
    if normalized in models:
        entry = models[normalized]
        if isinstance(entry, dict):
            return {
                "input_price_per_million": float(entry.get("input_price_per_million") or 0),
                "output_price_per_million": float(entry.get("output_price_per_million") or 0),
            }
    # 包含匹配：qwen-max-latest 命中 qwen-max。
    for key, entry in models.items():
        if key and key in normalized and isinstance(entry, dict):
            return {
                "input_price_per_million": float(entry.get("input_price_per_million") or 0),
                "output_price_per_million": float(entry.get("output_price_per_million") or 0),
            }
    return None


def estimate_cost(
    model: str,
    kind: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """按模型与 token 数估算费用（元）。

    参数说明：
        model: 模型名。
        kind: 调用类型（chat/embedding/rerank/other）。
        input_tokens: 输入 token 数。
        output_tokens: 输出 token 数。
    返回：
        估算费用（元）；无价格配置时按 kind 默认价估算。
    """
    price = price_for(model, kind)
    if price is None:
        price = _kind_default(kind)
    input_cost = max(0, int(input_tokens or 0)) * price["input_price_per_million"] / 1_000_000
    output_cost = max(0, int(output_tokens or 0)) * price["output_price_per_million"] / 1_000_000
    return round(input_cost + output_cost, 6)


def record_usage_source(source: str, kind: str) -> None:
    """记录用量来源分布指标（provider/estimate/unknown）。"""
    label = source if source in {"provider", "estimate", "unknown"} else "unknown"
    record_usage_token_source(label, kind)


__all__ = [
    "estimate_cost",
    "load_pricing",
    "price_for",
    "record_usage_source",
]
