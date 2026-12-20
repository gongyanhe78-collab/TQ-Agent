"""T08 成本与配额的数据模型：用量事件、聚合查询与配额状态。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ModelUsageEvent:
    """一次模型调用的用量明细（真实 usage 或估算）。

    参数说明：
        event_id: 事件编号（UUID）。
        user_id: 用户编号。
        org_id: 组织编号（预留多租户维度）。
        session_id: 会话编号（可为空）。
        run_id: Agent 运行编号（可为空）。
        trace_id: Langfuse Trace ID（可为空）。
        request_id: HTTP 请求贯穿 ID。
        model: 模型名。
        kind: 调用类型（chat/supervisor/embedding/rerank/intent/other）。
        token_source: provider（真实 usage）/ estimate（字符估算）/ unknown。
        input_tokens: 输入 token 数。
        output_tokens: 输出 token 数。
        estimated_cost: 估算费用（元，依据定价配置）。
        duration_seconds: 调用耗时（秒）。
        status: success/error/timeout/cancelled。
        created_at: 事件时间。
    """

    event_id: str
    user_id: str
    org_id: str = "default"
    session_id: str = ""
    run_id: str = ""
    trace_id: str = ""
    request_id: str = ""
    model: str = ""
    kind: str = "other"
    token_source: str = "unknown"
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost: float = 0.0
    duration_seconds: float = 0.0
    status: str = "success"
    created_at: datetime = field(default_factory=lambda: datetime.now())

    def to_row(self) -> dict[str, Any]:
        """转换为 ORM 行可接受的字典。"""
        return {
            "event_id": self.event_id,
            "user_id": self.user_id,
            "org_id": self.org_id,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "model": self.model,
            "kind": self.kind,
            "token_source": self.token_source,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost": self.estimated_cost,
            "duration_seconds": self.duration_seconds,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class QuotaStatus:
    """用户当日配额状态与剩余额度。

    参数说明：
        user_id: 用户编号。
        used_tokens: 当日已消耗 token 数。
        daily_quota: 每日配额上限。
        remaining_tokens: 剩余额度（下限 0）。
        ratio: 已用比例（0~1 以上；超限时 >1）。
        over_limit: 是否超限。
        downgrade: 超限后是否降级放行。
    """

    user_id: str
    used_tokens: int
    daily_quota: int
    remaining_tokens: int
    ratio: float
    over_limit: bool
    downgrade: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转换为对外 JSON 安全字典。"""
        return {
            "user_id": self.user_id,
            "used_tokens": self.used_tokens,
            "daily_quota": self.daily_quota,
            "remaining_tokens": self.remaining_tokens,
            "ratio": round(self.ratio, 4),
            "over_limit": self.over_limit,
            "downgrade": self.downgrade,
        }


@dataclass(frozen=True)
class UsageQuery:
    """用量聚合查询条件。

    参数说明：
        user_id: 用户编号（为空表示全部用户）。
        org_id: 组织编号（为空表示全部组织）。
        since: 起始时间（为空表示当日 0 点）。
        until: 截止时间（为空表示当前时间）。
        group_by: 聚合维度（date/model/kind/agent/org）。
    """

    user_id: str = ""
    org_id: str = ""
    since: datetime | None = None
    until: datetime | None = None
    group_by: str = "date"


@dataclass(frozen=True)
class CostSummary:
    """聚合结果：总量与按维度分组的明细。

    参数说明：
        total_tokens: token 总量。
        total_cost: 估算费用总量（元）。
        call_count: 模型调用次数。
        groups: [{key, tokens, cost, calls}]。
    """

    total_tokens: int
    total_cost: float
    call_count: int
    groups: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转换为对外 JSON 安全字典。"""
        return {
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 4),
            "call_count": self.call_count,
            "groups": self.groups,
        }
