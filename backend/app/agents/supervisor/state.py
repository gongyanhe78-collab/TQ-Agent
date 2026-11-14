"""主 Agent（Supervisor）证据包：跨子 Agent 共享的请求状态。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.services.query.models import CaseEvidence, ChunkEvidence, CountEvidence, ImageEvidence, QueryFilters


@dataclass
class AgentState:
    """Supervisor ReAct 循环的证据包（共享状态）。

    参数说明：
        request_id: 请求贯穿 ID（HTTP X-Request-Id，随 trace 与审计字段走）。
        question: 用户原始问题。
        filters: API 显式结构化条件；为空时由意图解析推断。
        top_k: 文本证据候选数。
        slots: 意图槽位（disasters/regions/year/dates/metrics/location_question）。
        cases: PostgreSQL 结构化个例证据（PG Agent / 快速路径写入）。
        chunks: Milvus 文本块证据（Milvus Agent 写入）。
        images: 对象存储图件证据（Object Agent 写入）。
        agent_runs: 每轮子 Agent 调度审计记录。
        warnings: 检索告警列表。
        evidence_sufficient: 早停标志（规则判定，不靠 LLM 拍脑袋）。
        termination_reason: 请求终止原因。
    """

    question: str
    request_id: str = ""
    filters: QueryFilters | None = None
    top_k: int = 10
    slots: dict[str, Any] = field(default_factory=dict)
    cases: list[CaseEvidence] = field(default_factory=list)
    chunks: list[ChunkEvidence] = field(default_factory=list)
    images: list[ImageEvidence] = field(default_factory=list)
    counts: CountEvidence | None = None
    agent_runs: list[dict[str, Any]] = field(default_factory=list)
    delegation_replies: list[dict[str, Any]] = field(default_factory=list)
    matched_cases: list[dict[str, Any]] = field(default_factory=list)
    forecast_summary: dict[str, Any] = field(default_factory=dict)
    forecast_tips: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    evidence_sufficient: bool = False
    termination_reason: str = "completed"

    def has_evidence(self) -> bool:
        """是否至少存在个例或文本证据。"""
        return bool(self.cases or self.chunks)

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全字典（供响应与日志使用）。"""
        return {
            "slots": self.slots,
            "cases": [case.to_dict() for case in self.cases],
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "images": [image.to_dict() for image in self.images],
            "counts": self.counts.to_dict() if self.counts else None,
            "agent_runs": list(self.agent_runs),
            "delegation_replies": list(self.delegation_replies),
            "matched_cases": list(self.matched_cases),
            "forecast_summary": dict(self.forecast_summary),
            "forecast_tips": list(self.forecast_tips),
            "warnings": list(self.warnings),
            "evidence_sufficient": self.evidence_sufficient,
            "termination_reason": self.termination_reason,
        }
