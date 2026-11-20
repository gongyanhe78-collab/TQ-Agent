"""Smart Case Match LangGraph 的单一职责节点集合（rebuild 版）。

与旧分支差异：
- store 换成 PgMilvusDataStore（PG + Milvus + 对象存储）；
- 去掉 audit / progress 强耦合：节点状态写入 state["node_status"]，
  同时通过 Langfuse child_trace_scope 埋点（未启用时静默跳过）；
- 固定返回 top3；响应不含 audit 字段。
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter, sleep
from typing import Any

from app.core.langfuse import child_trace_scope, update_observation

from ..infrastructure.data_store import PgMilvusDataStore
from ..llm.llm_schemas import VALID_REFERENCE_SOURCES
from ..llm.llm_service import SmartCaseLlmService
from ..matching.dimension_profiles import resolve_dimension_profile
from ..matching.enrichment import enrich_selected_cases
from ..matching.matching import add_semantic_scores, fuse_scores, normalize_query, structured_recall
from ..matching.selection import TIE_SCORE_GAP, apply_llm_tie_break, select_cases
from ..matching.semantic_rerank import rerank_semantic_hits
from . import progress

MAX_PRIMARY_EVIDENCE_IMAGES = 6
MAX_SUPPLEMENTAL_IMAGES = 6
# top3 逐例 LLM 并发（A3 并行化）：从 2 提升到 3，与固定 top3 对齐
CASE_REFERENCE_MAX_WORKERS = 3
# 逐例提炼经过原始校验或协议修复后都属于有效LLM结果，不能被误计为降级。
VALID_REFERENCE_LLM_STATUSES = {"called", "called_repaired"}

# 参考经验、文字证据和图片图注共用同一套业务主题，避免仅凭同页或同 chunk 产生伪关联。
EVIDENCE_TOPIC_TERMS = {
    "降水": ("降水", "雨强", "降雨", "降水量", "累计雨量", "大暴雨", "暴雨"),
    "风": ("大风", "阵风", "雷暴大风", "风速", "风力", "风廓线"),
    "温度": ("气温", "降温", "变温", "低温", "高温", "零度线", "0℃线", "冷垫"),
    "雪": ("降雪", "积雪", "雪深", "雨雪", "暴雪", "雨夹雪", "相态"),
    "环流": (
        "500hPa", "700hPa", "850hPa", "副高", "切变", "急流", "水汽", "环流", "气压场",
        "高度场", "温度场", "槽", "脊", "阻塞高压", "冷高压", "冷空气", "气旋", "冷锋",
    ),
    "雷达": ("雷达", "回波", "组合反射率", "短时强降水"),
    "沙尘": ("沙尘", "扬沙", "浮尘", "能见度", "退偏振比"),
    "能见度": ("能见度", "浓雾", "大雾", "雾"),
    "对流": ("强对流", "雷暴", "冰雹", "对流云"),
}

# 当前查询主题允许使用的辅助证据主题，例如雪过程可由温度场和环流配置图共同支撑。
QUERY_TOPIC_COMPATIBILITY = {
    "雪": {"雪", "温度", "环流", "雷达"},
    "降水": {"降水", "环流", "雷达", "对流"},
    "风": {"风", "环流", "对流", "沙尘"},
    "温度": {"温度", "环流", "雪"},
    "环流": {"环流", "温度", "降水", "风", "雪", "对流"},
    "雷达": {"雷达", "降水", "对流", "雪"},
    "沙尘": {"沙尘", "风", "环流"},
    "能见度": {"能见度", "温度", "环流", "风"},
    "对流": {"对流", "雷达", "降水", "风", "环流"},
}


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
            "node_status": self._node_ok(state, "normalize_input", started, case_count=len(cases)),
        }

    def structured_recall(self, state: dict[str, Any]) -> dict[str, Any]:
        """执行地区、灾种和季节主导的结构化召回。"""
        started = perf_counter()
        candidates = structured_recall(state["query"], state["all_cases"])
        progress.update(state["run_id"], "structured_recall", f"已召回 {len(candidates)} 个结构化候选", 22)
        return {
            "candidate_cases": candidates,
            "node_status": self._node_ok(state, "structured_recall", started, candidate_count=len(candidates)),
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
            "node_status": self._node_ok(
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
        ranked = self._attach_semantic_evidence(state["candidate_cases"], state["query"])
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
            "node_status": self._node_ok(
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
            "node_status": self._node_ok(state, "enrich_cases", started, enriched_count=len(enriched)),
        }

    def extract_case_references(self, state: dict[str, Any]) -> dict[str, Any]:
        """并发逐例提炼参考经验，失败时降级为可溯源规则摘要。"""
        started = perf_counter()
        cases = state.get("enriched_cases") or []
        if not cases:
            return {
                "case_references": [],
                "warnings": list(state.get("warnings") or []),
                "node_status": self._node_ok(state, "extract_case_references", started, reference_count=0),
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
            "node_status": self._node_ok(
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
            "node_status": self._node_ok(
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
        matched_cases = self.build_matched_cases(state)
        warnings = list(dict.fromkeys(state.get("warnings") or []))
        completeness_warnings = self._result_completeness_warnings(state, matched_cases)
        warnings = list(dict.fromkeys(warnings + completeness_warnings))
        status = "completed" if not warnings else "degraded"
        final_output = {
            "run_id": state["run_id"],
            "status": status,
            "query_summary": self._query_summary(state["query"]),
            "matched_cases": matched_cases[:3],
            "forecast_summary": dict(state.get("forecast_summary") or {}),
            "forecast_tips": list(state.get("forecast_tips") or [])[:6],
            "warnings": warnings,
        }
        progress.update(state["run_id"], "assemble_result", "正在校验并组装最终结果", 98)
        return {
            "final_output": final_output,
            "node_status": self._node_ok(
                state, "assemble_result", started, output_case_count=len(matched_cases)
            ),
        }

    @staticmethod
    def _result_completeness_warnings(
        state: dict[str, Any],
        matched_cases: list[dict[str, Any]],
    ) -> list[str]:
        """按业务输出契约判断是否真正完整，避免空研判被误标为正常完成。"""
        warnings = []
        if not matched_cases:
            warnings.append("没有找到达到质量门槛的历史个例。")
            return warnings
        if len(matched_cases) < 3:
            warnings.append(f"有效匹配个例仅 {len(matched_cases)} 个，低于业务期望数量。")
        referenced = sum(1 for item in matched_cases if item.get("key_references"))
        if referenced < len(matched_cases):
            warnings.append(f"有 {len(matched_cases) - referenced} 个匹配个例缺少可核验参考经验。")
        summary = state.get("forecast_summary") or {}
        if not all(summary.get(key) for key in ("similarity_assessment", "core_features", "main_risk")):
            warnings.append("核心结论摘要字段不完整。")
        valid_tips = [
            item for item in state.get("forecast_tips") or []
            if item.get("support_case_ids") and item.get("evidence_chunk_ids") and item.get("text")
        ]
        if len(valid_tips) < 3:
            warnings.append(f"仅生成 {len(valid_tips)} 条证据完整的综合预报提示，低于业务要求的 3 条。")
        return warnings

    def build_matched_cases(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """从当前图状态构造匹配个例，供同步结果和流式阶段共同复用。"""
        reference_map = {str(item.get("case_id")): item for item in state.get("case_references") or []}
        matched_cases = []
        for case in state.get("enriched_cases") or []:
            case_id = str(case.get("case_id") or "")
            reference = reference_map.get(case_id, {})
            reasons = list(
                reference.get("match_reasons")
                or case.get("llm_match_reasons")
                or case.get("structured_reasons")
                or []
            )
            key_references, images, supplemental_images = self._organize_case_evidence(
                state.get("query") or {},
                case,
                list(reference.get("reference_points") or []),
                list(case.get("evidence_images") or []),
            )
            matched_cases.append({
                "case_id": case_id,
                "rank": int(case.get("rank") or len(matched_cases) + 1),
                "title": str(case.get("title") or case_id),
                "date_range": str(case.get("date_range") or ""),
                "disaster_types": list(case.get("disaster_types") or []),
                "affected_areas": list(case.get("affected_areas") or []),
                "source_pdf": str(case.get("source_pdf") or ""),
                "retrieval_score": float(case.get("retrieval_score") or 0.0),
                "score_breakdown": {
                    **dict(case.get("score_breakdown") or {}),
                    "semantic": float(case.get("semantic_score") or 0.0),
                    "structured": float(case.get("structured_score") or 0.0),
                },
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
                "candidate_assessment_available": bool(case.get("candidate_assessment_available")),
                "reference_source": str(reference.get("reference_source") or ""),
                "reference_status": str(reference.get("reference_status") or ""),
                "match_reasons": reasons[:4],
                "key_references": key_references,
                "key_differences": list(reference.get("differences") or []),
                "similarities": list(reference.get("similarities") or []),
                "historical_warnings": list(case.get("historical_warnings") or []),
                "evidence_images": images,
                "supplemental_images": supplemental_images,
                "score_notes": _score_notes(case),
            })
        return matched_cases

    def _attach_semantic_evidence(
        self,
        candidates: list[dict[str, Any]],
        query: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """同时提供语义代表片段和诊断指标片段，让候选模型能逐项深入比较。"""
        profile = resolve_dimension_profile(query or {})
        diagnostic_terms = list(dict.fromkeys([
            *(str(value) for value in profile.get("signal_terms") or []),
            *(str(value) for value in profile.get("metrics") or []),
            *(str(value) for value in (query or {}).get("disaster_types") or []),
        ]))
        result = []
        for candidate in candidates:
            evidence = []
            used_chunk_ids = set()
            for chunk_id in candidate.get("semantic_chunk_ids") or []:
                chunk = self.store.get_chunk(str(chunk_id))
                if not chunk:
                    continue
                used_chunk_ids.add(str(chunk_id))
                evidence.append({
                    "chunk_id": str(chunk_id),
                    "source_pdf": str(chunk.get("source_pdf") or ""),
                    "content": self._diagnostic_excerpt(str(chunk.get("content") or ""), diagnostic_terms),
                    "evidence_role": "semantic",
                })
            diagnostic_candidates = []
            for chunk in self.store.get_case_chunks(candidate):
                chunk_id = str(chunk.get("chunk_id") or "")
                if chunk_id in used_chunk_ids:
                    continue
                content = str(chunk.get("content") or "")
                matched_terms = [term for term in diagnostic_terms if term and term in content]
                if not matched_terms:
                    continue
                diagnostic_candidates.append((len(set(matched_terms)), chunk_id, chunk, matched_terms))
            diagnostic_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            # 每个候选最多补两段指标证据，控制输入长度的同时覆盖强度、机制和演变信息。
            for _, chunk_id, chunk, matched_terms in diagnostic_candidates[:2]:
                evidence.append({
                    "chunk_id": chunk_id,
                    "source_pdf": str(chunk.get("source_pdf") or ""),
                    "content": self._diagnostic_excerpt(str(chunk.get("content") or ""), diagnostic_terms),
                    "evidence_role": "diagnostic",
                    "matched_terms": list(dict.fromkeys(matched_terms))[:8],
                })
            result.append({**candidate, "semantic_evidence": evidence})
        return result

    @staticmethod
    def _diagnostic_excerpt(content: str, terms: list[str], limit: int = 500) -> str:
        """优先截取包含当前灾种指标的句子，避免简单截断漏掉雨强、阵风或演变信息。"""
        sentences = [value.strip() for value in re.split(r"(?<=[。；！？])", content) if value.strip()]
        matched = [sentence for sentence in sentences if any(term and term in sentence for term in terms)]
        selected = matched[:3] or sentences[:2]
        return "".join(selected)[:limit]

    def _organize_case_evidence(
        self,
        query: dict[str, Any],
        case: dict[str, Any],
        reference_points: list[dict[str, Any]],
        evidence_images: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """按证据主题筛选参考经验与图片，避免仅凭同页或同 chunk 产生伪关联。"""
        key_references = []
        for point in reference_points:
            text = str(point.get("text") or "").strip()
            if not text:
                continue
            chunk_ids = [str(value) for value in point.get("evidence_chunk_ids") or [] if str(value)]
            if not chunk_ids:
                continue
            key_references.append({
                "text": text[:300],
                "evidence_chunk_ids": chunk_ids[:3],
                "source": "llm",
            })
        # 主题过滤：参考经验必须与当前查询主题可解释交集一致。
        query_topics = self._query_topics(query)
        filtered = []
        for item in key_references:
            text = str(item.get("text") or "")
            topic_match = any(term in text for term in query_topics) or not query_topics
            if topic_match:
                filtered.append(item)
        key_references = filtered[:4]

        primary_images, supplemental_images = [], []
        case_topics = self._query_topics(query)
        for image in evidence_images:
            caption = str(image.get("caption") or "")
            if not caption:
                continue
            if not self._caption_within_case_range(case, caption):
                continue
            if any(term in caption for term in case_topics) or not case_topics:
                if len(primary_images) < MAX_PRIMARY_EVIDENCE_IMAGES:
                    primary_images.append(image)
                elif len(supplemental_images) < MAX_SUPPLEMENTAL_IMAGES:
                    supplemental_images.append(image)
            elif len(supplemental_images) < MAX_SUPPLEMENTAL_IMAGES:
                supplemental_images.append(image)
        return key_references, primary_images, supplemental_images

    @staticmethod
    def _query_topics(query: dict[str, Any]) -> set[str]:
        """把查询灾种映射为证据主题集合。"""
        topics = set()
        for disaster in query.get("disaster_types") or []:
            for topic, terms in EVIDENCE_TOPIC_TERMS.items():
                if any(term in str(disaster) for term in terms) or str(disaster) in terms:
                    topics.add(topic)
        # 灾种为空时不做主题过滤，避免误伤。
        return topics

    @staticmethod
    def _caption_within_case_range(case: dict[str, Any], caption: str) -> bool:
        """判断图注日期是否落在该个例的过程日期范围内（防跨过程图件串用）。"""
        case_range = re.search(
            r"(?:20\d{2}\s*年\s*)?(?P<start_month>\d{1,2})\s*月\s*(?P<start_day>\d{1,2})\s*(?:日|号)?"
            r"\s*[-~～至到]\s*(?:20\d{2}\s*年\s*)?(?:(?P<end_month>\d{1,2})\s*月\s*)?(?P<end_day>\d{1,2})\s*(?:日|号)?",
            str(case.get("date_range") or ""),
        )
        if not case_range:
            return True
        start_month = int(case_range.group("start_month"))
        start_day = int(case_range.group("start_day"))
        end_month = int(case_range.group("end_month") or start_month)
        end_day = int(case_range.group("end_day"))
        crosses_year = (end_month, end_day) < (start_month, start_day)
        caption_dates = []
        current_month = start_month
        for match in re.finditer(
            r"(?:(?:20\d{2})\s*年\s*)?(?:(?P<month>\d{1,2})\s*月\s*)?"
            r"(?P<day>\d{1,2})\s*(?:日|号)",
            str(caption or ""),
        ):
            if match.group("month"):
                current_month = int(match.group("month"))
            day = int(match.group("day"))
            if 1 <= current_month <= 12 and 1 <= day <= 31:
                caption_dates.append((current_month, day))
        if not caption_dates:
            return True
        for month, day in caption_dates:
            if not crosses_year:
                if (start_month, start_day) <= (month, day) <= (end_month, end_day):
                    return True
                continue
            if (month, day) >= (start_month, start_day) or (month, day) <= (end_month, end_day):
                return True
        return False

    @staticmethod
    def _node_ok(state: dict[str, Any], node: str, started: float, **details: Any) -> dict[str, Any]:
        """记录节点状态快照，并通过 Langfuse observation 落盘。"""
        snapshot = dict(state.get("node_status") or {})
        entry = {
            "status": "ok",
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
            "details": details,
        }
        snapshot[node] = entry
        with child_trace_scope(
            name=f"smart_case_match.node.{node}",
            as_type="span",
            input={"node": node, **details},
        ) as obs:
            update_observation(obs, output=entry, metadata={"node": node})
        return snapshot

    @staticmethod
    def _query_summary(query: dict[str, Any]) -> dict[str, Any]:
        """返回页面确认用的查询摘要，隐藏内部拼接提示文本。"""
        return {
            "process_name": query.get("process_name"),
            "start_date": query.get("start_date"),
            "end_date": query.get("end_date"),
            "date_text": query.get("date_text"),
            "disaster_types": query.get("disaster_types"),
            "affected_areas": query.get("affected_areas"),
            "observation_description": query.get("observation_description"),
            "circulation_description": query.get("circulation_description"),
            "requested_count": query.get("top_n"),
        }


def _score_notes(case: dict[str, Any]) -> list[str]:
    """生成面向业务人员的分数说明，解释各分项来源。"""
    notes = []
    breakdown = case.get("score_breakdown") or {}
    if "disaster" in breakdown:
        notes.append(f"灾种匹配 {breakdown.get('disaster')}")
    if "area" in breakdown:
        notes.append(f"落区匹配 {breakdown.get('area')}")
    if "temporal" in breakdown:
        notes.append(f"季节/时段匹配 {breakdown.get('temporal')}")
    if case.get("semantic_rerank_available"):
        notes.append("已应用语义精排微调")
    return notes
