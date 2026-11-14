"""内存进度表：SSE 流式阶段按 run_id 记录节点进度（同步接口不依赖）。"""
from __future__ import annotations

import threading
from time import perf_counter
from typing import Any

# run_id → {node, message, percentage, started_at_ms}
_PROGRESS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_MAX_ENTRIES = 512


def update(run_id: str, node: str, message: str, percentage: int) -> None:
    """记录节点进度快照。"""
    with _LOCK:
        if len(_PROGRESS) >= _MAX_ENTRIES and run_id not in _PROGRESS:
            _PROGRESS.clear()
        _PROGRESS[run_id] = {
            "node": str(node),
            "message": str(message),
            "percentage": max(0, min(100, int(percentage))),
            "updated_at_ms": round(perf_counter() * 1000),
        }


def get(run_id: str) -> dict[str, Any] | None:
    """读取进度快照；不存在返回 None。"""
    with _LOCK:
        item = _PROGRESS.get(str(run_id))
        return dict(item) if item else None


def remove(run_id: str) -> None:
    """删除进度快照（任务结束后调用）。"""
    with _LOCK:
        _PROGRESS.pop(str(run_id), None)