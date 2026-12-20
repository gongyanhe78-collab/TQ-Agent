"""Smart Case Match LangGraph 的单一职责节点集合（rebuild 版）。

与旧分支差异：
- store 换成 PgMilvusDataStore（PG + Milvus + 对象存储）；
- 去掉 audit / progress 强耦合：节点状态写入 state["node_status"]，
  同时通过 Langfuse child_trace_scope 埋点（未启用时静默跳过）；
- 固定返回 top3；响应不含 audit 字段。
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter, sleep
from typing import Any

from ..infrastructure.data_store import PgMilvusDataStore
from ..llm.llm_schemas import VALID_REFERENCE_SOURCES
from ..llm.llm_service import SmartCaseLlmService
from ..matching.dimension_profiles import resolve_dimension_profile
from ..matching.enrichment import enrich_selected_cases
from ..matching.normalize import normalize_query
from ..matching.scoring import add_semantic_scores, fuse_scores, structured_recall
from ..matching.selection import TIE_SCORE_GAP, apply_llm_tie_break, select_cases
from ..matching.semantic_rerank import rerank_semantic_hits
from . import progress
from .node_builders import (
    _attach_semantic_evidence,
    build_matched_cases,
)
from .node_helpers import _node_ok, _query_summary, _result_completeness_warnings

# top3 逐例 LLM 并发（A3 并行化）：从 2 提升到 3，与固定 top3 对齐
CASE_REFERENCE_MAX_WORKERS = 3
# 逐例提炼经过原始校验或协议修复后都属于有效LLM结果，不能被误计为降级。
VALID_REFERENCE_LLM_STATUSES = {"called", "called_repaired"}


class SmartCaseGraphNodes:
    """保存节点依赖，并为 StateGraph 提供可观测的节点函数。

    参数说明：
        store: PgMilvusDataStore（只读数据源）。
        embedding_client: DashScopeEmbeddingClient。
        rerank_client: DashScopeRerankClient。
        llm_service: SmartCaseLlmService。
    """

    def __init__(
        self,
        store: PgMilvusDataStore,
        embedding_client: Any,
        rerank_client: Any,
        llm_service: SmartCaseLlmService,
    ):
        self.store = store
        self.embedding_client = embedding_client
        self.rerank_client = rerank_client
        self.llm_service = llm_service

    def normalize_input(self, state: dict[str, Any]) -> dict[str, Any]:
        """标准化输入，并加载全部个例列表。"""
        started = perf_counter()
        query = normalize_query(state["request"])
        cases = list(self.store.cases)
        progress.update(state["run_id"], "normalize_input", f"输入已标准化，共 {len(cases)} 个历史个例", 8)
        return {
            "query": query,
            "all_cases": cases,
            "warnings": list(state.get("warnings") or []),
            "node_status": _node_ok(state, "normalize_input", started, case_count=len(cases)),
        }

    def structured_recall(self, state: dict[str, Any]) -> dict[str, Any]:
        """执行地区、灾种和季节主导的结构化召回。"""
        started = perf_counter()
        candidates = structured_recall(state["query"], state["all_cases"])
        progress.update(state["run_id"], "structured_recall", f"已召回 {len(candidates)} 个结构化候选", 22)
        return {
            "candidate_cases": candidates,
            "node_status": _node_ok(state, "structured_recall", started, candidate_count=len(candidates)),
        }
    def semantic_supplement(self, state: dict[str, Any]) -> dict[str, Any]:
        """在结构化候选所属 chunk 内补充语义分并执行专用 Rerank 精排。"""
        started = perf_counter()
        candidates, warnings = add_semantic_scores(
            state["query"],
            state["candidate_cases"],
            self.store,
            self.embedding_client,
        )
        candidates, rerank_status, rerank_warnings = rerank_semantic_hits(
            state["query"],
            candidates,
            self.store,
            self.rerank_client,
        )
        warnings = list(dict.fromkeys([*warnings, *rerank_warnings]))
        ranked = fuse_scores(candidates)
        progress.update(state["run_id"], "semantic_supplement", f"语义补充完成（rerank={rerank_status}）", 38)
        return {
            "candidate_cases": ranked,
            "warnings": warnings,
            "node_status": _node_ok(
                state,
                "semantic_supplement",
                started,
                rerank_status=rerank_status,
                semantic_available_count=sum(1 for item in ranked if item.get("semantic_available")),
            ),
        }

    def rank_and_select(self, state: dict[str, Any]) -> dict[str, Any]:
        """LLM 近分微调 + 质量门槛 + 多样性选择，固定取相似度最高的 3 个。

        耗时优化：确定性融合分相邻差距足够大（≥ TIE_SCORE_GAP）时，
        排序已经稳定，跳过 LLM 近分微调（省 8s 级时延）；只有近分梯队内
        才调用 LLM 打破平局，保证质量不降。
        """
        started = perf_counter()
        ranked = _attach_semantic_evidence(self.store, state["candidate_cases"], state["query"])
        ordered_case_ids: list[str] = []
        assessments: dict[str, dict[str, Any]] = {}
        rerank_status = "not_available"
        if self._needs_llm_rerank(ranked):
            try:
                ordered_case_ids, assessments, rerank_status = self.llm_service.rerank(
                    state["query"], ranked, deadline=state.get("deadline_monotonic")
                )
            except TypeError:
                ordered_case_ids, assessments, rerank_status = self.llm_service.rerank(state["query"], ranked)
        else:
            rerank_status = "skipped_threshold"
        dimension_profile = resolve_dimension_profile(state["query"])
        adjusted = apply_llm_tie_break(ranked, ordered_case_ids, assessments, dimension_profile)
        selected, warnings = select_cases(adjusted, 3, str(state["query"].get("diversity_mode") or "moderate"))
        progress.update(state["run_id"], "rank_and_select", f"已选出 {len(selected)} 个相似个例", 52)
        return {
            "scored_cases": adjusted,
            "selected_cases": selected,
            "warnings": list(dict.fromkeys([*(state.get("warnings") or []), *warnings])),
            "node_status": _node_ok(
                state,
                "rank_and_select",
                started,
                llm_rerank_status=rerank_status,
                selected_count=len(selected),
            ),
        }

    def _needs_llm_rerank(self, ranked: list[dict[str, Any]]) -> bool:
        """判断是否需要 LLM 近分微调：近分梯队内才需要。

        参数说明：
            ranked: 已融合语义分的候选个例列表。
        返回：
            True 表示相邻候选分差过小（排序不稳）需要 LLM 打破平局；
            False 表示确定性分差足够大，可直接按分数排序。
        """
        if len(ranked) < 2:
            return False
        # 只关心最终可能入选的前 6 名，排名靠后的分差无关紧要。
        top = sorted(
            ranked,
            key=lambda item: float(item.get("retrieval_score") or 0.0),
            reverse=True,
        )[:6]
        scores = [float(item.get("retrieval_score") or 0.0) for item in top]
        for index in range(len(scores) - 1):
            if scores[index] - scores[index + 1] < TIE_SCORE_GAP:
                return True
        return False

    def enrich_cases(self, state: dict[str, Any]) -> dict[str, Any]:
        """为入选个例准备精选正文、历史预警和图片证据。"""
        started = perf_counter()
        enriched = enrich_selected_cases(state["query"], state["selected_cases"], self.store)
        progress.update(state["run_id"], "enrich_cases", f"已完成 {len(enriched)} 个个例证据富化", 62)
        return {
            "enriched_cases": enriched,
            "node_status": _node_ok(state, "enrich_cases", started, enriched_count=len(enriched)),
        }

    def extract_case_references(self, state: dict[str, Any]) -> dict[str, Any]:
        """并发逐例提炼参考经验，失败时降级为可溯源规则摘要。"""
        started = perf_counter()
        cases = state.get("enriched_cases") or []
        if not cases:
            return {
                "case_references": [],
                "warnings": list(state.get("warnings") or []),
                "node_status": _node_ok(state, "extract_case_references", started, reference_count=0),
            }
        total = len(cases)
        references: list[dict[str, Any] | None] = [None] * total
        statuses: Counter[str] = Counter()
        completed = 0
        with ThreadPoolExecutor(max_workers=CASE_REFERENCE_MAX_WORKERS) as executor:
            futures = {
                executor.submit(self._extract_one_reference_with_retry, state, case): index
                for index, case in enumerate(cases)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    reference, status = future.result()
                except Exception as exc:
                    logger = __import__("logging").getLogger("uvicorn.error")
                    logger.exception("[SmartCaseMatch][Reference] 逐例提炼异常 case=%s error=%s",
                                     cases[index].get("case_id"), exc)
                    reference, status = self.llm_service._fallback_case_reference(
                        state["query"], cases[index]
                    ), "failed"
                    reference["reference_source"] = "rule_fallback"
                case = cases[index]
                reference_source = str(reference.get("reference_source") or "")
                if status in VALID_REFERENCE_LLM_STATUSES and reference.get("reference_points"):
                    reference_source = reference_source or ("llm_repaired" if status == "called_repaired" else "llm_valid")
                else:
                    reference_source = "rule_fallback"
                reference = {
                    **reference,
                    "reference_source": reference_source,
                    "reference_status": status,
                    "case_title": str(case.get("title") or ""),
                    "date_range": str(case.get("date_range") or ""),
                    "retrieval_score": float(case.get("retrieval_score") or 0.0),
                    "mechanism_score": case.get("mechanism_score"),
                    "intensity_score": case.get("intensity_score"),
                    "dimension_scores": dict(case.get("dimension_scores") or {}),
                    "metric_scores": dict(case.get("metric_scores") or {}),
                    "missing_metrics": list(case.get("missing_metrics") or []),
                    "missing_dimensions": list(case.get("missing_dimensions") or []),
                    "dimension_compatibility": case.get("dimension_compatibility"),
                    "dimension_raw_compatibility": case.get("dimension_raw_compatibility"),
                    "dimension_coverage": case.get("dimension_coverage"),
                    "dimension_profile": case.get("dimension_profile"),
                    "dimension_assessment_source": case.get("dimension_assessment_source"),
                }
                references[index] = reference
                statuses[status] += 1
                completed += 1
                progress.update(
                    state["run_id"],
                    "extract_case_references",
                    f"正在提炼第 {completed}/{total} 个相似个例",
                    68 + int(14 * completed / total),
                )
        progress.update(state["run_id"], "extract_case_references", "相似个例参考提炼完成", 82)
        warnings = list(state.get("warnings") or [])
        failed = sum(count for status, count in statuses.items() if status not in VALID_REFERENCE_LLM_STATUSES)
        if failed:
            warnings.append(f"有 {failed} 个历史个例未完成有效 LLM 提炼，已明确降级为可溯源规则摘要。")
        return {
            "case_references": [item for item in references if item is not None],
            "warnings": warnings,
            "node_status": _node_ok(
                state,
                "extract_case_references",
                started,
                reference_statuses=dict(statuses),
                reference_count=sum(1 for item in references if item is not None),
            ),
        }

    def _extract_one_reference_with_retry(
        self,
        state: dict[str, Any],
        case: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """逐例提炼未通过时等待后重试一次，覆盖偶发模型漂移和证据过滤失败。"""
        reference, status = self._extract_one_reference(state, case)
        if status not in VALID_REFERENCE_LLM_STATUSES or not reference.get("reference_points"):
            sleep(0.05)
            reference, retry_status = self._extract_one_reference(state, case)
            if retry_status in VALID_REFERENCE_LLM_STATUSES and reference.get("reference_points"):
                reference["reference_source"] = "llm_repaired"
                return reference, "called_repaired"
            return reference, retry_status
        return reference, status

    def _extract_one_reference(
        self,
        state: dict[str, Any],
        case: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """调用逐例提炼，并兼容不支持截止时间参数的本地测试或旧适配器。"""
        try:
            return self.llm_service.extract_case_reference(
                state["query"], case, deadline=state.get("deadline_monotonic")
            )
        except TypeError as exc:
            if "deadline" not in str(exc):
                raise
            return self.llm_service.extract_case_reference(state["query"], case)

    def synthesize_forecast_tips(self, state: dict[str, Any]) -> dict[str, Any]:
        """跨个例综合生成预报结论摘要与分级提示。"""
        started = perf_counter()
        references = state.get("case_references") or []
        try:
            synthesis, status = self.llm_service.synthesize(
                state["query"], references, deadline=state.get("deadline_monotonic")
            )
        except TypeError:
            synthesis, status = self.llm_service.synthesize(state["query"], references)
        summary = synthesis.get("forecast_summary") or {}
        tips = synthesis.get("forecast_tips") or []
        valid_references = [
            item for item in references
            if str(item.get("reference_source") or "") in VALID_REFERENCE_SOURCES
        ]
        excluded_count = len(references) - len(valid_references)
        warnings = list(state.get("warnings") or [])
        if excluded_count:
            warnings.append(f"综合研判已排除 {excluded_count} 个规则降级参考，未将其计入跨个例共识。")
        if status != "called":
            warnings.append(f"综合预报提示未完成有效 LLM 生成（{status}），已使用保守摘要。")
        progress.update(state["run_id"], "synthesize_forecast_tips", "综合研判完成", 92)
        return {
            "forecast_summary": summary,
            "forecast_tips": tips,
            "warnings": warnings,
            "node_status": _node_ok(
                state,
                "synthesize_forecast_tips",
                started,
                synthesis_status=status,
                synthesis_reference_count=len(valid_references),
                tip_count=len(tips),
                summary_available=bool(summary),
            ),
        }

    def assemble_result(self, state: dict[str, Any]) -> dict[str, Any]:
        """清理内部正文和向量字段，组装唯一对外结果（固定 top3、无 audit）。"""
        started = perf_counter()
        matched_cases = build_matched_cases(state)
        warnings = list(dict.fromkeys(state.get("warnings") or []))
        completeness_warnings = _result_completeness_warnings(state, matched_cases)
        warnings = list(dict.fromkeys(warnings + completeness_warnings))
        status = "completed" if not warnings else "degraded"
        final_output = {
            "run_id": state["run_id"],
            "status": status,
            "query_summary": _query_summary(state["query"]),
            "matched_cases": matched_cases[:3],
            "forecast_summary": dict(state.get("forecast_summary") or {}),
            "forecast_tips": list(state.get("forecast_tips") or [])[:6],
            "warnings": warnings,
        }
        progress.update(state["run_id"], "assemble_result", "正在校验并组装最终结果", 98)
        return {
            "final_output": final_output,
            "node_status": _node_ok(
                state, "assemble_result", started, output_case_count=len(matched_cases)
            ),
        }
