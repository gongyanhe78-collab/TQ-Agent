"""动态配置服务（阶段8：灰度发布）。

职责：
- 在静态配置之上叠加动态配置覆盖（如 dashscope_chat_model 可被灰度切换）；
- 按灰度规则（default_value + variants[value, weight, user_group, conditions]）
  对每个请求解析生效值：user_group 命中优先，其次按
  stable_hash(user_id + key) % 1000 与累计权重分桶，未落入变体则用默认值；
- 供管理员接口列出/更新/删除配置，实时调整灰度比例（weight=1 全量新，
  删除/空 variants 一键回退），并把变更写入审计（由路由层完成）。
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable

from app.core.config import Settings
from app.core.config_ctx import set_model_resolution

# 缓存 TTL（秒）：避免每个请求都查库；管理员更新后主动失效。
_CACHE_TTL_SECONDS = 5.0

# 已知可被动态覆盖的静态配置键 → 从 Settings 取静态默认值的函数。
# 后续新增可灰度键只需在此登记，其余 key 也允许管理员维护（无静态默认时
# default_value 必填，resolution 直接使用动态默认）。
STATIC_DEFAULTS: dict[str, Callable[[Settings], Any]] = {
    "dashscope_chat_model": lambda s: s.dashscope_chat_model,
    "dashscope_supervisor_model": lambda s: s.dashscope_supervisor_model,
    "dashscope_embedding_model": lambda s: s.dashscope_embedding_model,
    "dashscope_rerank_model": lambda s: s.dashscope_rerank_model,
}


def _stable_hash(text: str) -> int:
    """对 user_id+key 做确定性哈希（0~999），保证同一用户同一配置结果稳定。"""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 1000


def _matches_conditions(conditions: dict[str, Any] | None, ctx: dict[str, Any]) -> bool:
    """按简单条件规则匹配请求上下文（支持 user_id_in / role_in，AND 语义）。"""
    if not conditions:
        return True
    user_id = str(ctx.get("user_id") or "")
    role = str(ctx.get("role") or "")
    if "user_id_in" in conditions:
        allowed = [str(item) for item in (conditions["user_id_in"] or [])]
        if not (user_id and user_id in allowed):
            return False
    if "role_in" in conditions:
        allowed = [str(item) for item in (conditions["role_in"] or [])]
        if not (role and role in allowed):
            return False
    return True


class ConfigService:
    """动态配置解析与管理员维护。

    参数说明：
        repository: ConfigRepository（读写 app_configs 表）。
        settings: 项目配置（提供静态默认值与总开关）。
        enabled: 是否启用动态覆盖；关闭时 resolve 恒返回静态默认（管理员仍可维护）。
    """

    def __init__(self, repository: Any, settings: Settings, enabled: bool = False) -> None:
        self.repository = repository
        self.settings = settings
        self.enabled = bool(enabled)
        self._cache: dict[str, tuple[float, dict[str, Any] | None]] = {}

    # ---------- 缓存 ----------

    def _invalidate(self, key: str) -> None:
        """失效单个配置缓存。"""
        self._cache.pop(key, None)

    def _load(self, key: str) -> dict[str, Any] | None:
        """读取带缓存的配置行；缓存过期后回源 DB。"""
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and cached[0] > now:
            return cached[1]
        row = self.repository.get(key)
        self._cache[key] = (now + _CACHE_TTL_SECONDS, row)
        return row

    # ---------- 静态默认 ----------

    def static_default(self, key: str) -> Any:
        """返回已知键的静态默认值；未知键返回 None。"""
        resolver = STATIC_DEFAULTS.get(key)
        return resolver(self.settings) if resolver else None

    # ---------- 解析 ----------

    def resolve(
        self,
        key: str,
        user_id: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """按灰度规则解析某配置键的请求级生效值。

        参数说明：
            key: 配置键（如 dashscope_chat_model）。
            user_id: 当前用户 ID（分桶与 user_group 匹配用）。
            role: 当前用户角色（conditions.role_in 匹配用）。
        返回：
            {"key", "value", "variant", "config_version", "source"}；
            source 为 "static"（未启用/无配置）或 "dynamic"。
        """
        # 总开关关闭或未知键 → 静态默认。
        if not self.enabled or key not in STATIC_DEFAULTS:
            return {
                "key": key,
                "value": self.static_default(key),
                "variant": None,
                "config_version": 0,
                "source": "static",
            }
        row = self._load(key)
        if row is None:
            return {
                "key": key,
                "value": self.static_default(key),
                "variant": None,
                "config_version": 0,
                "source": "static",
            }
        rule = row.get("rule") or {}
        if not bool(rule.get("enabled", True)):
            return {
                "key": key,
                "value": self.static_default(key),
                "variant": None,
                "config_version": int(row.get("version") or 1),
                "source": "static",
            }
        variants = rule.get("variants") or []
        ctx = {"user_id": user_id, "role": role}
        bucket = _stable_hash(f"{key}:{user_id or ''}")
        cumulative = 0
        for index, variant in enumerate(variants):
            if not isinstance(variant, dict) or "value" not in variant:
                continue
            # 条件匹配优先：user_group 列表或 conditions 命中直接采用该变体。
            user_group = variant.get("user_group")
            if isinstance(user_group, list) and user_id and str(user_id) in {
                str(item) for item in user_group
            }:
                return self._resolved(row, key, variant["value"], variant, index)
            if variant.get("conditions") and _matches_conditions(variant.get("conditions"), ctx):
                return self._resolved(row, key, variant["value"], variant, index)
            # 权重分桶：stable_hash(user_id+key) % 1000 < 累计权重*1000。
            try:
                weight = float(variant.get("weight") or 0.0)
            except (TypeError, ValueError):
                weight = 0.0
            weight = max(0.0, min(1.0, weight))
            cumulative += int(weight * 1000)
            if bucket < cumulative:
                return self._resolved(row, key, variant["value"], variant, index)
        # 未落入任何变体 → 动态规则里的默认值（无则静态默认）。
        default_value = rule.get("default_value")
        if default_value is None:
            default_value = self.static_default(key)
        return self._resolved(row, key, default_value, None, -1)

    @staticmethod
    def _resolved(
        row: dict[str, Any],
        key: str,
        value: Any,
        variant: dict[str, Any] | None,
        index: int,
    ) -> dict[str, Any]:
        """组装解析结果：variant 标签优先取显式 label，否则按变体序号。"""
        label = None
        if variant is not None:
            label = str(variant.get("label") or variant.get("value") or f"v{index + 1}")
        return {
            "key": key,
            "value": value,
            "variant": label,
            "config_version": int(row.get("version") or 1),
            "source": "dynamic",
        }

    def apply_request_models(
        self,
        user_id: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        """解析当前请求的主/子 Agent 对话模型灰度结果并写入请求上下文。

        参数说明：
            user_id: 当前用户 ID。
            role: 当前用户角色。
        返回：
            chat 槽位（dashscope_chat_model）解析结果字典（兼容旧返回值）。
        """
        # 主/子 Agent 分层模型各自独立灰度：chat（子 Agent/普通对话）与
        # supervisor（主 Agent）。只有动态解析命中时才写对应槽位；静态默认
        # 不写覆盖，模型客户端自然落到 settings 默认值。
        chat_resolved = self.resolve("dashscope_chat_model", user_id=user_id, role=role)
        supervisor_resolved = self.resolve("dashscope_supervisor_model", user_id=user_id, role=role)
        resolution: dict[str, Any] = {}
        if chat_resolved.get("source") == "dynamic":
            resolution["chat"] = {
                "model": str(chat_resolved["value"] or ""),
                "variant": chat_resolved.get("variant"),
                "config_version": chat_resolved.get("config_version", 0),
                "key": "dashscope_chat_model",
            }
        if supervisor_resolved.get("source") == "dynamic":
            resolution["supervisor"] = {
                "model": str(supervisor_resolved["value"] or ""),
                "variant": supervisor_resolved.get("variant"),
                "config_version": supervisor_resolved.get("config_version", 0),
                "key": "dashscope_supervisor_model",
            }
        set_model_resolution(resolution if resolution else None)
        return chat_resolved

    # ---------- 管理员维护 ----------

    def list_configs(self) -> dict[str, Any]:
        """列出全部动态配置，并附当前无用户上下文下的解析结果。"""
        items = []
        for row in self.repository.list_all():
            resolved = self.resolve(row["key"], user_id=None)
            items.append({**row, "resolved": resolved})
        return {"items": items, "total": len(items)}

    def upsert(
        self,
        key: str,
        rule: dict[str, Any],
        updated_by: str | None = None,
    ) -> dict[str, Any]:
        """新增/更新配置并校验规则；写入后失效缓存。

        参数说明：
            key: 配置键。
            rule: 灰度规则 {default_value, variants, enabled}。
            updated_by: 操作者（管理员 user_id）。
        返回：
            更新后的配置行字典。
        """
        validated = self._validate_rule(key, rule)
        row = self.repository.upsert(key, validated, updated_by=updated_by)
        self._invalidate(key)
        return row

    def delete(self, key: str, updated_by: str | None = None) -> bool:
        """删除配置（一键回退到静态默认）并失效缓存。"""
        deleted = self.repository.delete(key)
        self._invalidate(key)
        return deleted

    @staticmethod
    def _validate_rule(key: str, rule: dict[str, Any]) -> dict[str, Any]:
        """校验并规范化灰度规则；非法规则抛 ValueError。"""
        if not isinstance(rule, dict):
            raise ValueError("规则必须是 JSON 对象")
        variants = rule.get("variants") or []
        if not isinstance(variants, list):
            raise ValueError("variants 必须是数组")
        total_weight = 0.0
        normalized: list[dict[str, Any]] = []
        for variant in variants:
            if not isinstance(variant, dict) or "value" not in variant:
                raise ValueError("每个变体必须包含 value")
            weight = variant.get("weight")
            if weight is not None:
                try:
                    weight = float(weight)
                except (TypeError, ValueError):
                    raise ValueError("weight 必须是 0~1 的数字") from None
                if weight < 0 or weight > 1:
                    raise ValueError("weight 必须在 0~1 之间")
                total_weight += weight
            normalized.append({**variant, "weight": weight})
        if total_weight > 1.0 + 1e-9:
            raise ValueError("变体权重之和不能超过 1")
        if "default_value" not in rule and key not in STATIC_DEFAULTS:
            raise ValueError(f"未知配置键 {key} 必须提供 default_value")
        return {
            "default_value": rule.get("default_value"),
            "variants": normalized,
            "enabled": bool(rule.get("enabled", True)),
        }


__all__ = ["ConfigService", "STATIC_DEFAULTS", "_stable_hash"]