"""评测数据模型：黄金样例、数据集清单、单例结果与汇总报告。"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field


class GoldenCase(BaseModel):
    """单条黄金评测样例。

    参数说明：
        case_id: 唯一标识（如 golden-v1-route-001）。
        category: 类别（路由/检索/统计/RAG/相似/多轮/故障）。
        question: 用户问题原文。
        conversation_setup: 可选的多轮前置对话，用于多轮记忆类样例。
        expected_route: 期望的路由值（hybrid/structured_cases/similar_cases/agent_loop/general_chat）。
        expected_case_codes: 期望命中的个例编码（如 2025-07-03）。
        expected_chunk_ids: 期望命中的原文块 ID（有则做 Hit@k 校验）。
        expected_chunk_types: 期望命中的块类型（summary/circulation/weather_facts 等）。
        required_facts: 回答必须包含的事实片段（做必含事实覆盖校验）。
        forbidden_claims: 回答不得出现的结论（做禁止结论校验）。
        max_latency_ms: 单例最大耗时门槛（毫秒）。
        top_k: 检索候选数量。
        knowledge_version: 知识库版本标识。
        prompt_version: 提示词版本标识。
        model_expected: 期望模型配置（provider/model/temperature 等），JSON 键名 model_config。
    """

    case_id: str
    category: str
    question: str
    conversation_setup: list[str] = Field(default_factory=list)
    expected_route: str
    expected_case_codes: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_chunk_types: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    max_latency_ms: int = 60000
    tags: list[str] = Field(default_factory=list)
    top_k: int = 10
    knowledge_version: str = "risk-rebuild-20261111"
    prompt_version: str = "rebuild-v1"
    model_expected: dict[str, Any] = Field(default_factory=dict, alias="model_config")


class GoldenManifest(BaseModel):
    """数据集清单：版本、创建日期、类别分布与数据集哈希。

    参数说明：
        dataset_version: 数据集版本号（如 golden-v1）。
        created_at: 创建日期（YYYY-MM-DD）。
        category_distribution: 各类别样例数量。
        knowledge_version: 知识库版本。
        prompt_version: 提示词版本。
        model_config: 期望模型配置。
        dataset_sha256: 数据集规范化 JSON 的 SHA-256，运行前一致性校验。
    """

    dataset_version: str
    created_at: str
    category_distribution: dict[str, int]
    knowledge_version: str
    prompt_version: str
    model_expected: dict[str, Any] = Field(default_factory=dict, alias="model_config")
    dataset_sha256: str


class GoldenDataset(BaseModel):
    """数据集文件根对象。"""

    dataset_version: str
    knowledge_version: str
    cases: list[GoldenCase] = Field(default_factory=list)

    def dataset_sha256(self) -> str:
        """按规范化 JSON（字段排序、无多余空白）计算数据集 SHA-256。

        返回：
            数据集哈希，用于与清单比对、拒绝不一致运行。
        """
        payload = json.dumps(
            self.model_dump(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EvaluationCaseResult(BaseModel):
    """单例执行结果（含期望值快照，供指标函数独立计算）。"""

    case_id: str
    category: str
    question: str
    expected_route: str = ""
    expected_case_codes: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_chunk_types: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    actual_route: str = ""
    actual_case_codes: list[str] = Field(default_factory=list)
    actual_chunk_ids: list[str] = Field(default_factory=list)
    answer: str = ""
    contexts: list[str] = Field(default_factory=list)  # 回答所用检索上下文文本（供 Ragas 客观指标评估）
    cited_evidence_ids: list[str] = Field(default_factory=list)
    no_result: bool = False
    abstained: bool = False
    latency_ms: int = 0
    offline_fixture: bool = False
    error: str = ""


class EvaluationReport(BaseModel):
    """单次评测汇总报告（JSON 与 Markdown 同源生成）。"""

    git_commit: str = "unknown"
    dataset_sha256: str = ""
    dataset_version: str = ""
    started_at: str = ""
    ended_at: str = ""
    real_model: bool = False
    summary: dict[str, float] = Field(default_factory=dict)
    results: list[EvaluationCaseResult] = Field(default_factory=list)

    @property
    def failures(self) -> list[EvaluationCaseResult]:
        """返回失败样例（有错误、无结果但期望有结果、或路由未命中）。"""
        failed: list[EvaluationCaseResult] = []
        for item in self.results:
            if item.error:
                failed.append(item)
                continue
            if item.expected_route and item.actual_route != item.expected_route:
                failed.append(item)
                continue
            if item.expected_case_codes and not (
                set(item.expected_case_codes) & set(item.actual_case_codes)
            ):
                failed.append(item)
        return failed
