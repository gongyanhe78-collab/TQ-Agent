"""内存进度表：SSE 流式阶段按 run_id 记录节点进度（同步接口不依赖）。"""
from __future__ import annotations

import logging
import threading
from time import perf_counter
from typing import Any, Callable

LOGGER = logging.getLogger("uvicorn.error")

# run_id → {node, message, percentage, started_at_ms}
_PROGRESS: dict[str, dict[str, Any]] = {}
# run_id → 进度监听回调（子 Agent 内部进度 → SSE 桥接，任务结束由调用方移除）
_LISTENERS: dict[str, Callable[[dict[str, Any]], None]] = {}
_LOCK = threading.Lock()
_MAX_ENTRIES = 512


def update(run_id: str, node: str, message: str, percentage: int) -> None:
    """记录节点进度快照，并通知已注册的监听回调（如有）。

    参数说明：
        run_id: 本次运行唯一标识。
        node: 当前执行节点名。
        message: 面向用户的中文进度文案（如"正在提炼第 2/3 个相似个例"）。
        percentage: 0-100 的进度百分比。
    """
    snapshot = {
        "node": str(node),
        "message": str(message),
        "percentage": max(0, min(100, int(percentage))),
        "updated_at_ms": round(perf_counter() * 1000),
    }
    with _LOCK:
        if len(_PROGRESS) >= _MAX_ENTRIES and str(run_id) not in _PROGRESS:
            _PROGRESS.clear()
        _PROGRESS[str(run_id)] = snapshot
        listener = _LISTENERS.get(str(run_id))
    if listener is not None:
        try:
            listener(dict(snapshot))
        except Exception:  # noqa: BLE001 - 监听回调失败不能影响主链路
            LOGGER.exception("[SmartCaseMatch][Progress] 监听回调异常 run_id=%s", run_id)


def set_listener(run_id: str, callback: Callable[[dict[str, Any]], None]) -> None:
    """注册进度监听；同一 run_id 重复注册会覆盖旧回调。

    参数说明：
        run_id: 本次运行唯一标识。
        callback: 收到进度快照 dict 时调用的回调（含 node/message/percentage）。
    """
    with _LOCK:
        _LISTENERS[str(run_id)] = callback


def remove_listener(run_id: str) -> None:
    """移除进度监听（任务结束必须调用，避免监听泄漏）。"""
    with _LOCK:
        _LISTENERS.pop(str(run_id), None)


def get(run_id: str) -> dict[str, Any] | None:
    """读取进度快照；不存在返回 None。"""
    with _LOCK:
        item = _PROGRESS.get(str(run_id))
        return dict(item) if item else None


def remove(run_id: str) -> None:
    """删除进度快照（任务结束后调用）。"""
    with _LOCK:
        _PROGRESS.pop(str(run_id), None)
