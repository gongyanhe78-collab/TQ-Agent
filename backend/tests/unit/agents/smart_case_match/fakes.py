"""相似个例匹配单元测试用的假数据源 / 假模型客户端（不依赖外部服务）。"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date as date_type
from typing import Any

from app.services.query.models import QueryFilters


class FakeDataStore:
    """内存版 PgMilvusDataStore：固定个例 + 每例固定 chunk + 图片/预警。

    参数说明：
        cases: 内部 case 形状的个例列表。
        chunks: chunk 字典列表（chunk_id/case_id/case_code/content/source_pdf）。
        images: 图片字典列表（image_id/case_id/caption/url）。
    """

    def __init__(
        self,
        cases: list[dict[str, Any]],
        chunks: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
    ):
        self._cases = cases
        self._chunks = chunks or []
        self._images = images or []
        self._chunk_cache: dict[str, dict[str, Any]] = {}
        self.last_search_question: str | None = None
        self.last_search_case_ids: list[str] | None = None

    @property
    def cases(self) -> list[dict[str, Any]]:
        """全量个例。"""
        return list(self._cases)

    def list_cases(self, filters: QueryFilters, limit: int = 200) -> list[dict[str, Any]]:
        """按过滤条件（简化：仅灾种/区域前缀匹配）返回个例。"""
        result = self._cases
        if filters.disasters:
            result = [
                case for case in result
                if any(disaster in (case.get("disaster_types") or []) for disaster in filters.disasters)
            ]
        if filters.regions:
            result = [
                case for case in result
                if any(region in (case.get("affected_areas") or []) for region in filters.regions)
            ]
        return result[:limit]

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        items = self.get_cases([case_id])
        return items[0] if items else None

    def get_cases(self, case_ids: list[str]) -> list[dict[str, Any]]:
        by_id = {str(case.get("case_id")): case for case in self._cases}
        return [by_id[str(cid)] for cid in case_ids if str(cid) in by_id]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        return self._chunk_cache.get(str(chunk_id))

    def search_case_chunks(
        self,
        question: str,
        embedding: list[float],
        case_ids: list[str] | None,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """模拟 Milvus 召回：按问题中的灾种词与 chunk 内容重合度打分。"""
        self.last_search_question = question
        self.last_search_case_ids = list(case_ids) if case_ids else None
        pool = self._chunks
        if case_ids is not None:
            wanted = set(str(cid) for cid in case_ids)
            pool = [chunk for chunk in pool if str(chunk.get("case_id")) in wanted]
        scored = []
        for chunk in pool:
            content = str(chunk.get("content") or "")
            # 灾种词命中越多分越高；至少给一个基础分，保证每例都有语义分。
            hits = sum(1 for term in _query_terms(question) if term and term in content)
            score = min(0.95, 0.45 + 0.12 * hits)
            item = {
                **chunk,
                "score": round(score, 6),
            }
            scored.append(item)
            self._chunk_cache[str(chunk["chunk_id"])] = item
        scored.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
        return scored[:top_k]

    def get_case_chunks(self, case: dict[str, Any]) -> list[dict[str, Any]]:
        case_id = str(case.get("case_id") or "")
        return [
            item for item in self._chunk_cache.values()
            if str(item.get("case_id")) == case_id
        ]

    def get_case_embedding(self, case_id: str) -> list[float] | None:
        return [0.1, 0.2, 0.3]

    def get_case_images(
        self,
        case_ids: list[str],
        disasters: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        wanted = set(str(cid) for cid in case_ids)
        images = [img for img in self._images if str(img.get("case_id")) in wanted]
        return images[: limit or 6]

    def get_prior_warnings(
        self,
        case: dict[str, Any],
        case_start: date_type | None,
    ) -> list[dict[str, Any]]:
        records = []
        for warning in case.get("warnings") or []:
            issue_date = str(warning.get("issue_date") or "")
            try:
                parsed = date_type.fromisoformat(issue_date[:10])
            except ValueError:
                continue
            if case_start is not None and parsed >= case_start:
                continue
            records.append({
                "issue_date": parsed.isoformat(),
                "text": str(warning.get("content") or warning.get("warning_type") or "")[:500],
                "warning_type": str(warning.get("warning_type") or ""),
                "level": str(warning.get("level") or ""),
                "source_chunk_id": "",
            })
        records.sort(key=lambda item: item["issue_date"], reverse=True)
        return records[:5]

    def health(self) -> dict[str, Any]:
        return {
            "pg_case_count": len(self._cases),
            "milvus_configured": True,
            "embedding_available": True,
        }

def _query_terms(question: str) -> list[str]:
    """从问题文本中提取灾种关键词（与 matching.DISASTER_TERMS 对齐）。"""
    from app.agents.smart_case_match.matching.normalize import DISASTER_TERMS
    return [term for term in DISASTER_TERMS if term and term in str(question or "")]


class FakeEmbeddingClient:
    """假 Embedding：固定向量，可模拟不可用。"""

    def __init__(self, available: bool = True):
        self.available_flag = available
        self.called_with: list[str] = []

    def is_available(self) -> bool:
        return self.available_flag

    def embed_query(self, text: str) -> list[float]:
        self.called_with.append(str(text))
        return [0.1, 0.2, 0.3]


class FakeRerankClient:
    """假 Rerank：按原顺序返回并把 score 写回相关度（可模拟不可用/失败）。"""

    def __init__(self, available: bool = True, fail: bool = False):
        self.available_flag = available
        self.fail = fail
        self.last_question: str | None = None
        self.last_hits: list[Any] | None = None

    def is_available(self) -> bool:
        return self.available_flag

    def rerank(self, question: str, hits: list[Any], top_n: int) -> list[Any]:
        self.last_question = str(question)
        self.last_hits = list(hits)
        if self.fail:
            raise RuntimeError("rerank failed")
        ordered = []
        total = max(1, len(hits))
        for index, hit in enumerate(hits):
            ordered.append(replace(hit, score=1.0 - index / total))
        return ordered[:top_n]


class FakeChatClient:
    """假聊天客户端：按工具名返回预设 tool_calls（可模拟失败/不可用）。

    参数说明：
        handlers: dict[tool_name → (messages, tools) -> dict 响应]；
            未命中时走 default_handler。
        available: 是否可用。
        fail: 为 True 时所有调用抛异常。
    """

    def __init__(
        self,
        handlers: dict[str, Any] | None = None,
        available: bool = True,
        fail: bool = False,
    ):
        self.handlers = handlers or {}
        self.available_flag = available
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return self.available_flag

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self.calls.append({
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
        })
        if self.fail:
            raise RuntimeError("chat failed")
        tool_name = ""
        if tools:
            tool_name = str((tools[0].get("function") or {}).get("name") or "")
        handler = self.handlers.get(tool_name)
        if handler is None:
            # 支持最长前缀匹配（如 case_reference_ 前缀匹配任意 case_id）。
            candidates = [
                (len(key), key) for key in self.handlers
                if key != "__default__" and tool_name.startswith(key)
            ]
            if candidates:
                _, matched_key = max(candidates)
                handler = self.handlers[matched_key]
        if handler is None:
            handler = self.handlers.get("__default__")
        if handler is None:
            # 默认返回空 tool_calls，触发降级路径。
            return {"content": "", "tool_calls": []}
        return handler(messages, tools)


def tool_call_response(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """构造一个带 arguments 的 tool_call 响应。"""
    return {
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(payload, ensure_ascii=False),
                }
            }
        ],
    }


def build_agent_with_fakes(
    cases: list[dict[str, Any]],
    chunks: list[dict[str, Any]] | None = None,
    images: list[dict[str, Any]] | None = None,
    embedding_available: bool = True,
    rerank_available: bool = True,
    rerank_fail: bool = False,
    chat_handlers: dict[str, Any] | None = None,
    chat_available: bool = True,
    chat_fail: bool = False,
    redis_client: Any | None = None,
) -> Any:
    """用假数据源 + 假模型组装一个可直接 run 的 SmartCaseMatchAgent。"""
    from app.agents.smart_case_match.agent import SmartCaseMatchAgent
    from app.agents.smart_case_match.llm.llm_service import SmartCaseLlmService
    from app.core.config import Settings

    store = FakeDataStore(cases, chunks, images)
    embedding = FakeEmbeddingClient(embedding_available)
    rerank = FakeRerankClient(rerank_available, rerank_fail)
    chat = FakeChatClient(chat_handlers, available=chat_available, fail=chat_fail)
    llm = SmartCaseLlmService(chat)
    # 测试默认禁用 Redis 缓存，避免与真实 Redis 交互；缓存测试自行注入假客户端。
    if redis_client is None:
        from app.storage.redis.client import RedisClient

        redis_client = RedisClient("redis://localhost:6379/0", enabled=False)
    return SmartCaseMatchAgent(
        Settings.from_env(),
        store=store,  # type: ignore[arg-type]
        embedding_client=embedding,
        rerank_client=rerank,
        chat_client=chat,
        llm_service=llm,
        redis_client=redis_client,
    )


def default_chat_handlers(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """构造覆盖重排/逐例提炼/综合的默认假 LLM 响应。

    - candidate_llm_rerank：按候选原顺序返回，每个候选给中等动态分数；
    - case_reference_*：基于该 case 的 chunk 生成可核验参考点；
    - cross_case_synthesis：生成摘要 + 3 条提示（引用传入的 case_id/chunk_id）。
    """
    def _payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
        """从 user 消息中解析 DATA_BEGIN/DATA_END 包裹的载荷。"""
        user = str((messages[-1] or {}).get("content") or "")
        start = user.find("DATA_BEGIN\n")
        end = user.find("\nDATA_END")
        if start == -1 or end == -1:
            return {}
        try:
            value = json.loads(user[start + len("DATA_BEGIN\n"):end])
            return value if isinstance(value, dict) else {}
        except (TypeError, ValueError):
            return {}

    def rerank_handler(messages, tools):
        data = _payload(messages)
        candidates = data.get("候选个例") or []
        case_ids = [str(item.get("case_id")) for item in candidates if item.get("case_id")]
        return tool_call_response("candidate_llm_rerank", {
            "ordered_case_ids": case_ids,
            "candidate_assessments": [
                {"case_id": case_id, "dimension_scores": {"mechanism": 0.7}, "metric_scores": {}}
                for case_id in case_ids
            ],
        })

    def reference_handler(messages, tools):
        data = _payload(messages)
        history = data.get("历史个例") or {}
        case_id = str(history.get("case_id") or "")
        chunks = history.get("正文片段") or []
        chunk_ids = [
            str(item.get("chunk_id")) for item in chunks
            if str(item.get("chunk_id") or "").strip()
        ]
        if not chunk_ids:
            chunk_ids = [f"chunk-{case_id}-1"]
        tool_name = f"case_reference_{case_id}"
        return tool_call_response(tool_name, {
            "match_reasons": ["灾种一致且过程时段接近"],
            "reference_points": [{
                "text": "该配置下过程累计降水量较大，小时雨强明显，需关注短时强降水。",
                "evidence_chunk_ids": chunk_ids[:1],
            }],
            "similarities": ["历史过程同样以短时强降水为主"],
            "differences": ["历史过程持续时间较短；当前过程持续时间更长"],
            "warning_references": [],
        })

    def synthesis_handler(messages, tools):
        data = _payload(messages)
        references = data.get("逐例参考") or []
        case_ids = [
            str(item.get("case_id")) for item in references if str(item.get("case_id") or "")
        ]
        chunk_ids = [
            str(chunk_id)
            for item in references
            for point in (item.get("reference_points") or [])
            for chunk_id in (point.get("evidence_chunk_ids") or [])
        ]
        case_ids = list(dict.fromkeys(case_ids))
        chunk_ids = list(dict.fromkeys(chunk_ids))
        tips = []
        if case_ids and chunk_ids:
            tips = [
                {
                    "priority": 1,
                    "focus_object": "重点关注未来 24 小时降水落区与小时雨强",
                    "possible_bias": "数值模式对降雨量级可能偏小",
                    "suggested_action": "加密监测并滚动发布短时强降水预警",
                    "support_case_ids": [case_ids[0]],
                    "evidence_chunk_ids": [chunk_ids[0]],
                    "consensus_level": "单个例提示",
                    "confidence": 0.7,
                },
                {
                    "priority": 2,
                    "focus_object": "关注过程持续时间与累计雨量",
                    "possible_bias": "持续时间可能被低估",
                    "suggested_action": "对照历史个例订正累计雨量",
                    "support_case_ids": case_ids[:2],
                    "evidence_chunk_ids": chunk_ids[:2],
                    "consensus_level": "部分个例支持",
                    "confidence": 0.6,
                },
                {
                    "priority": 3,
                    "focus_object": "关注强对流伴随的雷暴大风",
                    "possible_bias": "风场预报可能偏弱",
                    "suggested_action": "加密观测并提前发布大风提示",
                    "support_case_ids": case_ids[:2],
                    "evidence_chunk_ids": chunk_ids[:2],
                    "consensus_level": "部分个例支持",
                    "confidence": 0.6,
                },
            ]
        return tool_call_response("cross_case_synthesis", {
            "forecast_summary": {
                "similarity_assessment": "相似度最高的历史个例在灾种与时段上接近。",
                "core_features": ["过程降水强度接近", "落区相近"],
                "main_risk": "需关注短时强降水引发的次生风险。",
                "confidence": 0.7,
                "support_case_ids": case_ids[:2],
            },
            "forecast_tips": tips,
        })

    return {
        "candidate_llm_rerank": rerank_handler,
        "case_reference_": reference_handler,
        "cross_case_synthesis": synthesis_handler,
        "__default__": lambda messages, tools: {"content": "", "tool_calls": []},
    }
