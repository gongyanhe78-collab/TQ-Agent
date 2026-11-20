"""相似个例智能匹配 Agent（rebuild 版）。

组装 PgMilvusDataStore / 模型客户端 / 8 节点 LangGraph；
对外提供 run()（同步全管线）、run_follow_up()（多轮追问短路径）与 health()。
"""
from __future__ import annotations

import logging
from time import perf_counter
from typing import Any, Callable
from uuid import uuid4

from app.core.config import Settings
from app.storage.redis.client import RedisClient
from app.services.model_client.chat import DashScopeChatClient
from app.services.model_client.embedding import DashScopeEmbeddingClient
from app.services.model_client.rerank import DashScopeRerankClient
from app.services.vector.hybrid import MilvusHybridRetriever

from .infrastructure.data_store import PgMilvusDataStore
from .llm.llm_service import SmartCaseLlmService
from .schemas import SmartCaseMatchRequest, SmartCaseMatchResponse
from .workflow import progress
from .workflow.graph import build_smart_case_graph

logger = logging.getLogger("uvicorn.error")


class SmartCaseMatchAgent:
    """相似个例智能匹配 Agent。

    参数说明：
        settings: 项目配置。
        store: 只读数据源；为空时按 settings 构造 PgMilvusDataStore。
        embedding_client: 查询向量客户端；为空时按 settings 构造。
        rerank_client: 专用重排客户端；为空时按 settings 构造。
        chat_client: 聊天模型客户端；为空时按 settings 构造。
        llm_service: LLM 任务封装；为空时基于 chat_client 构造。
        graph: 已编译的 8 节点 LangGraph；为空时自动构建。
    """

    def __init__(
        self,
        settings: Settings,
        store: PgMilvusDataStore | None = None,
        embedding_client: Any | None = None,
        rerank_client: Any | None = None,
        chat_client: Any | None = None,
        llm_service: SmartCaseLlmService | None = None,
        graph: Any | None = None,
        redis_client: RedisClient | None = None,
    ):
        self.settings = settings
        self.embedding_client = embedding_client or DashScopeEmbeddingClient(settings)
        retriever = MilvusHybridRetriever(settings)
        self.store = store or PgMilvusDataStore(
            settings, retriever, self.embedding_client
        )
        self.rerank_client = rerank_client or (
            DashScopeRerankClient(settings) if settings.dashscope_rerank_model else None
        )
        self.chat_client = chat_client or DashScopeChatClient(settings)
        self.llm_service = llm_service or SmartCaseLlmService(self.chat_client)
        self.graph = graph or build_smart_case_graph(
            self.store, self.embedding_client, self.rerank_client, self.llm_service
        )
        # 结果缓存客户端：Redis 不可用或未启用时所有操作静默降级，不影响主链路。
        self.redis_client = redis_client or RedisClient(
            settings.redis_url,
            enabled=bool(getattr(settings, "smart_case_match_cache_enabled", True)),
        )
        self._cache_ttl_seconds = int(
            getattr(settings, "smart_case_match_cache_ttl_seconds", None) or 21600
        )

    def run(
        self,
        request: SmartCaseMatchRequest,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> SmartCaseMatchResponse:
        """同步执行相似个例匹配（或追问短路径）。

        参数说明：
            request: 页面/主 Agent 提交的匹配请求。
            on_progress: 可选进度回调；8 节点图执行期间每个节点快照
                变化都会调用（SSE 桥接用），None 时不推送。
        返回：
            SmartCaseMatchResponse（固定 top3、不含 audit）。
        """
        # 多轮追问：携带 previous_results + follow_up 且没有新的结构化条件时，
        # 直接基于上次结果回答，不重跑 8 节点全管线。
        if request.previous_results and request.follow_up.strip() and not self._has_new_structured_conditions(request):
            return self.run_follow_up(request)
        # 结果缓存：首次全量跑完写入，命中时跳过整个 8 节点图 + 子 Agent 报告，
        # 可省 ~100s；追问/条件变化时按新 key 重新匹配，不做缓存命中。
        cache_key = self._cache_key(request)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        run_id = uuid4().hex
        state = {
            "run_id": run_id,
            "client_progress_id": str(request.progress_id or ""),
            "request": request.model_dump(),
            "warnings": [],
            "node_status": {},
            # A4 预算约束：给 8 节点图内 LLM 调用注入截止时间（perf_counter 单调时钟），
            # 超时由 llm_service._call_json 预检跳过并降级规则兜底，避免失控长生成。
            "deadline_monotonic": perf_counter() + self._deadline_seconds(),
        }
        # 进度桥接：注册监听后节点内 progress.update 会把快照实时推给
        # 上层回调（SSE），任务结束（含异常）必须移除，避免监听泄漏。
        if on_progress is not None:
            progress.set_listener(run_id, on_progress)
        try:
            result = self.graph.invoke(state)
        except Exception as exc:
            logger.exception("[SmartCaseMatch] 匹配管线失败 run_id=%s error=%s", run_id, exc)
            return SmartCaseMatchResponse(
                run_id=run_id,
                status="failed",
                query_summary={"process_name": request.process_name, "error": str(exc)},
                matched_cases=[],
                warnings=[f"相似个例匹配失败：{exc}"],
            )
        finally:
            if on_progress is not None:
                progress.remove_listener(run_id)
        output = result.get("final_output") or {}
        response = SmartCaseMatchResponse(
            run_id=run_id,
            status=str(output.get("status") or "degraded"),
            query_summary=dict(output.get("query_summary") or {}),
            matched_cases=list(output.get("matched_cases") or []),
            forecast_summary=dict(output.get("forecast_summary") or {}),
            forecast_tips=list(output.get("forecast_tips") or []),
            warnings=list(output.get("warnings") or []),
        )
        self._set_cached(cache_key, response)
        return response

    def run_follow_up(self, request: SmartCaseMatchRequest) -> SmartCaseMatchResponse:
        """多轮追问短路径：基于上一次匹配结果组织解释性回答。

        参数说明：
            request: 携带 previous_results（上次 SmartCaseMatchResponse）与
                follow_up 追问文本的请求。
        返回：
            保持原 matched_cases / forecast 不变，并给每个入选个例附加
            explanation（为什么入选、分数构成、可核验参考）。
        """
        previous = request.previous_results or {}
        follow_up = str(request.follow_up or "").strip()
        matched = list(previous.get("matched_cases") or [])
        explained = [_explain_case(case, follow_up) for case in matched]
        warnings = list(previous.get("warnings") or [])
        if not matched:
            warnings.append("上次匹配没有可用结果，追问无法解释，请携带新的灾种/区域/日期条件重新匹配。")
        query_summary = dict(previous.get("query_summary") or {})
        query_summary["follow_up"] = follow_up
        return SmartCaseMatchResponse(
            run_id=uuid4().hex,
            status=str(previous.get("status") or "completed"),
            query_summary=query_summary,
            matched_cases=explained,
            forecast_summary=dict(previous.get("forecast_summary") or {}),
            forecast_tips=list(previous.get("forecast_tips") or []),
            warnings=warnings,
        )

    def health(self) -> dict[str, Any]:
        """数据源与模型就绪状态。"""
        store_health = {}
        try:
            store_health = self.store.health()
        except Exception as exc:
            store_health = {"error": str(exc)}
        return {
            **store_health,
            "rerank_available": bool(
                self.rerank_client and getattr(self.rerank_client, "is_available", lambda: False)()
            ),
            "chat_available": bool(
                self.chat_client and getattr(self.chat_client, "is_available", lambda: False)()
            ),
        }

    def _deadline_seconds(self) -> float:
        """相似个例 8 节点图的 LLM 截止时长（秒），可由配置覆盖。"""
        return float(
            getattr(self.settings, "smart_case_match_deadline_seconds", None)
            or 120.0
        )

    def _cache_key(self, request: SmartCaseMatchRequest) -> str:
        """构造规范化缓存键：结构化条件 + 语义指纹，避免不同描述命中错误缓存。

        参数说明：
            request: 本次匹配请求。
        返回：
            Redis 键（smart_case_match:v1:<sha256>）。
        """
        import hashlib
        import json

        semantic_text = " ".join(
            str(value).strip()
            for value in (
                request.observation_description,
                request.circulation_description,
                request.intensity_description,
                request.raw_query,
            )
            if str(value).strip()
        )
        parts = {
            "process_name": request.process_name,
            "start_date": request.start_date,
            "end_date": request.end_date,
            "date": request.date,
            "disaster_types": sorted(request.disaster_types or []),
            "affected_areas": sorted(request.affected_areas or []),
            "diversity_mode": request.diversity_mode,
            "semantic": semantic_text,
        }
        canonical = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]
        return f"smart_case_match:v1:{digest}"

    def _get_cached(self, key: str) -> SmartCaseMatchResponse | None:
        """读取缓存结果；命中时剥离过期预签名图片 URL 并追加提示。

        参数说明：
            key: 缓存键。
        返回：
            命中时返回 SmartCaseMatchResponse（带 cached 提示）；否则返回 None。
        """
        raw = self.redis_client.get_json(key)
        if not raw:
            return None
        # 预签名图片 URL 会过期，命中缓存时剥离 URL，避免前端拿到失效链接。
        for case in raw.get("matched_cases") or []:
            for image_key in ("evidence_images", "supplemental_images"):
                for image in case.get(image_key) or []:
                    if isinstance(image, dict) and image.get("url"):
                        image["url"] = ""
        warnings = list(raw.get("warnings") or [])
        warnings.append("本次为缓存结果，历史个例图片访问链接未重新生成。")
        return SmartCaseMatchResponse(
            run_id=str(raw.get("run_id") or "cached"),
            status=str(raw.get("status") or "completed"),
            query_summary=dict(raw.get("query_summary") or {}),
            matched_cases=list(raw.get("matched_cases") or []),
            forecast_summary=dict(raw.get("forecast_summary") or {}),
            forecast_tips=list(raw.get("forecast_tips") or []),
            warnings=warnings,
        )

    def _set_cached(self, key: str, response: SmartCaseMatchResponse) -> None:
        """把完整结果写入缓存（仅 completed 且非空结果，避免缓存失败/空响应）。

        参数说明：
            key: 缓存键。
            response: 本次匹配响应。
        """
        if response.status != "completed" or not response.matched_cases:
            return
        self.redis_client.set_json(
            key, response.model_dump(), ttl_seconds=self._cache_ttl_seconds
        )

    @staticmethod
    def _has_new_structured_conditions(request: SmartCaseMatchRequest) -> bool:
        """判断是否出现新的灾种/区域/日期结构化条件（决定是否重跑全管线）。"""
        return bool(
            request.disaster_types
            or request.affected_areas
            or request.start_date
            or request.end_date
            or request.date
        )


def _explain_case(case: dict[str, Any], follow_up: str) -> dict[str, Any]:
    """生成单个入选个例的解释性说明（多轮追问用）。"""
    breakdown = case.get("score_breakdown") or {}
    parts = []
    if breakdown.get("structured") is not None:
        parts.append(f"结构化匹配分 {breakdown.get('structured')}")
    if breakdown.get("semantic") is not None:
        parts.append(f"语义相似分 {breakdown.get('semantic')}")
    if breakdown.get("disaster") is not None:
        parts.append(f"灾种维度 {breakdown.get('disaster')}")
    if breakdown.get("area") is not None:
        parts.append(f"落区维度 {breakdown.get('area')}")
    if breakdown.get("temporal") is not None:
        parts.append(f"季节维度 {breakdown.get('temporal')}")
    explanation = "；".join(parts) if parts else "依据结构化与语义综合评分入选"
    reasons = list(case.get("match_reasons") or [])
    if reasons:
        explanation += "；理由：" + "；".join(str(item) for item in reasons[:2])
    references = list(case.get("key_references") or [])
    if references:
        explanation += f"；可核验参考 {len(references)} 条"
    return {
        **case,
        "explanation": explanation,
        "follow_up": follow_up,
    }

