"""Prompt 版本管理与 A/B 解析（阶段7）。

- get_prompt(name, version=None)：取指定版本，默认取启用版本；
- render_prompt(name, params)：按 {placeholder} 渲染；
- publish_prompt / rollback_prompt / resolve_ab_variant：版本发布、回滚与 A/B 分桶。
"""

from __future__ import annotations

import hashlib
from typing import Any

from app.db.prompt_repository import PromptRepository


class PromptNotFound(KeyError):
    """模板不存在。"""


class PromptRegistry:
    """基于 DB 的 Prompt 版本库。

    参数说明：
        repository: PromptRepository。
        enabled: 是否启用；关闭时 get 返回 None（调用方回退硬编码默认）。
        default_version: "latest" 取启用版本；数字锁定固定版本。
    """

    def __init__(
        self,
        repository: PromptRepository,
        *,
        enabled: bool = True,
        default_version: str = "latest",
    ) -> None:
        self.repository = repository
        self.enabled = bool(enabled)
        self.default_version = str(default_version or "latest")

    def get_prompt(self, name: str, version: int | None = None) -> dict[str, Any] | None:
        """取模板；未启用或不存在返回 None。

        参数说明：
            name: 模板名。
            version: 指定版本；为空按 default_version 解析（latest 取启用版本）。
        返回：
            模板字典（含 content/version/params/ab_split）或 None。
        """
        if not self.enabled:
            return None
        resolved = version
        if resolved is None and self.default_version != "latest":
            try:
                resolved = int(self.default_version)
            except (TypeError, ValueError):
                resolved = None
        return self.repository.get(name, version=resolved)

    def render_prompt(self, name: str, params: dict[str, Any] | None = None) -> str:
        """按模板变量渲染。

        参数说明：
            name: 模板名。
            params: 渲染变量（如 {"context": ...}）；缺失占位符原样保留。
        返回：
            渲染后的模板文本；模板不存在抛 PromptNotFound。
        """
        template = self.get_prompt(name)
        if template is None:
            raise PromptNotFound(f"Prompt 模板不存在: {name}")
        content = str(template.get("content") or "")
        for key, value in (params or {}).items():
            content = content.replace("{" + str(key) + "}", str(value))
        return content

    def publish_prompt(
        self,
        name: str,
        content: str,
        params: dict[str, Any] | None = None,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """发布新版本并置为启用。"""
        return self.repository.publish(
            name=name,
            content=content,
            params=params,
            created_by=created_by,
        )

    def rollback_prompt(self, name: str, version: int) -> dict[str, Any] | None:
        """回滚到指定版本。"""
        return self.repository.rollback(name, version)

    def resolve_ab_variant(self, request_id: str, name: str) -> str:
        """按 request_id+name 哈希落到 A/B 桶。

        参数说明：
            request_id: 请求贯穿 ID（稳定分桶键）。
            name: 模板名。
        返回：
            "A" 或 "B"。B 版的 ab_split 表示 B 流量比例（0~1）。
        """
        template = self.get_prompt(name)
        if template is None or template.get("ab_split") is None:
            return "A"
        split = float(template.get("ab_split") or 0.0)
        if split <= 0:
            return "A"
        if split >= 1:
            return "B"
        digest = hashlib.sha256(f"{request_id}:{name}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 100
        return "B" if bucket < split * 100 else "A"

    def get_prompt_ab(self, name: str, request_id: str) -> dict[str, Any] | None:
        """按 request_id 分桶取 A/B 版本模板（运行时接入入口）。

        参数说明：
            name: 模板名。
            request_id: 请求贯穿 ID（稳定分桶键）。
        返回：
            A/B 桶对应版本模板字典；未启用 A/B（无 ab_split 或未设 b_version）时
            返回当前启用版本（等价 get_prompt(name)）；返回字典附 ab_bucket 字段
            便于日志/Langfuse 区分版本。
        """
        template = self.get_prompt(name)
        if template is None:
            return None
        if template.get("ab_split") is None or template.get("ab_b_version") is None:
            # 未启用 A/B：全量 A（与现状一致）。
            return template
        bucket = self.resolve_ab_variant(request_id, name)
        if bucket == "B":
            b_row = self.repository.get(name, version=int(template["ab_b_version"]))
            if b_row is None:
                # B 版缺失（被删除/回滚）时回退 A，保证可用。
                return {**template, "ab_bucket": "A"}
            return {**b_row, "ab_bucket": "B"}
        return {**template, "ab_bucket": "A"}

    def list_names(self) -> list[str]:
        """返回全部模板名。"""
        return self.repository.list_names()

    def versions(self, name: str) -> list[dict[str, Any]]:
        """返回某模板全部版本。"""
        return self.repository.versions(name)


__all__ = ["PromptNotFound", "PromptRegistry"]
