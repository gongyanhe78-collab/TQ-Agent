"""Redis 客户端封装：统一降级，Redis 不可用时不抛异常、不影响主链路。"""

from __future__ import annotations

import json
import logging
from typing import Any

LOGGER = logging.getLogger("uvicorn.error")


class RedisClient:
    """redis-py 的降级封装。

    参数说明：
        url: Redis 连接串，如 redis://localhost:6379/0。
        enabled: 是否启用；False 时所有操作直接降级返回。
        client: 可选注入的 redis 客户端（测试用），为空时按 url 懒创建。
    """

    def __init__(
        self,
        url: str,
        *,
        enabled: bool = True,
        client: Any | None = None,
    ) -> None:
        self.url = url
        self.enabled = bool(enabled)
        self._client = client
        self._degraded = False

    def _get_client(self) -> Any | None:
        """返回可用客户端；不可用或已降级时返回 None。"""
        if not self.enabled or self._degraded:
            return None
        if self._client is None:
            try:
                import redis

                self._client = redis.from_url(
                    self.url,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                    decode_responses=True,
                )
            except Exception as exc:
                self._degrade("init", exc)
                return None
        return self._client

    def _degrade(self, action: str, exc: Exception) -> None:
        """记录降级并永久关闭后续尝试（进程内 Redis 不可用视为长期不可用）。"""
        if not self._degraded:
            self._degraded = True
            LOGGER.warning("[redis] %s 失败，进入降级模式: %s", action, exc)

    # ---------- 基础操作 ----------

    def ping(self) -> bool:
        """探测 Redis 可用性。"""
        client = self._get_client()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except Exception as exc:
            self._degrade("ping", exc)
            return False

    def get_json(self, key: str) -> Any | None:
        """读取 JSON 值；不存在或降级时返回 None。"""
        client = self._get_client()
        if client is None:
            return None
        try:
            raw = client.get(key)
            return json.loads(raw) if raw else None
        except Exception as exc:
            self._degrade("get_json", exc)
            return None

    def set_json(self, key: str, value: Any, ttl_seconds: int | None = None) -> bool:
        """写入 JSON 值，可带 TTL；失败返回 False。"""
        client = self._get_client()
        if client is None:
            return False
        try:
            payload = json.dumps(value, ensure_ascii=False)
            if ttl_seconds:
                client.setex(key, int(ttl_seconds), payload)
            else:
                client.set(key, payload)
            return True
        except Exception as exc:
            self._degrade("set_json", exc)
            return False

    def set_json_if_absent(
        self,
        key: str,
        value: Any,
        ttl_seconds: int,
    ) -> bool | None:
        """原子写入 JSON 键；已存在返回 False，Redis 不可用返回 None。"""
        client = self._get_client()
        if client is None:
            return None
        try:
            payload = json.dumps(value, ensure_ascii=False)
            return bool(
                client.set(
                    key,
                    payload,
                    nx=True,
                    ex=max(1, int(ttl_seconds)),
                )
            )
        except Exception as exc:
            self._degrade("set_json_if_absent", exc)
            return None

    def rpush_json(self, key: str, value: Any) -> bool:
        """把 JSON 记录追加到 Redis 列表尾部（写缓冲）。"""
        client = self._get_client()
        if client is None:
            return False
        try:
            client.rpush(key, json.dumps(value, ensure_ascii=False))
            return True
        except Exception as exc:
            self._degrade("rpush_json", exc)
            return False

    def lrange_json(self, key: str, start: int = 0, end: int = -1) -> list[Any]:
        """读取 Redis 列表范围内的 JSON 记录。"""
        client = self._get_client()
        if client is None:
            return []
        try:
            rows = client.lrange(key, int(start), int(end))
            return [json.loads(row) for row in rows]
        except Exception as exc:
            self._degrade("lrange_json", exc)
            return []

    def delete(self, key: str) -> bool:
        """删除键；失败返回 False。"""
        client = self._get_client()
        if client is None:
            return False
        try:
            client.delete(key)
            return True
        except Exception as exc:
            self._degrade("delete", exc)
            return False

    def expire(self, key: str, ttl_seconds: int) -> bool:
        """为已有键设置/续期 TTL（滑动续期）。"""
        client = self._get_client()
        if client is None:
            return False
        try:
            client.expire(key, int(ttl_seconds))
            return True
        except Exception as exc:
            self._degrade("expire", exc)
            return False

    def llen(self, key: str) -> int:
        """返回列表长度；降级返回 0。"""
        client = self._get_client()
        if client is None:
            return 0
        try:
            return int(client.llen(key) or 0)
        except Exception as exc:
            self._degrade("llen", exc)
            return 0
