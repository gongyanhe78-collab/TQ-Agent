"""相似个例结构化召回、语义打分融合与评分理由构造。"""

from __future__ import annotations

import logging
import math
from time import perf_counter
from typing import Any

from ..infrastructure.data_store import PgMilvusDataStore
from .dimension_profiles import resolve_dimension_profile
from .normalize import (
    DISASTER_FAMILY,
    TITLE_DISASTER_TERMS,
    _duration_days,
    _duration_from_text,
    _expand_areas,
    _is_province_wide,
    _months_from_text,
)

logger = logging.getLogger("uvicorn.error")


def structured_recall(query: dict[str, Any], cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按地区、灾种、季节和过程时长完成第一阶段召回。

    对全部个例做三维度（区域/灾种/时间）打分，加权求和得到结构化分，
    按分数排序后取前 N 个作为候选，供后续语义精排使用。
    """
    scored = []
    dimension_profile = resolve_dimension_profile(query)
    structured_weights = dimension_profile.get("structured_weights") or {
        "area": 0.30,
        "disaster": 0.50,
        "temporal": 0.20,
    }
    for case in cases:
        disaster_gate_passed = not query.get("disaster_types") or _has_strong_disaster_match(query, case)
        # 分别计算三个维度的相似度得分
        breakdown = {
            "area": round(_area_score(query["affected_areas"], case.get("affected_areas") or []), 4),     # 区域匹配分
            "disaster": round(
                _disaster_score(
                    query["disaster_types"],
                    case,
                    query.get("primary_disaster_types"),
                    query.get("secondary_disaster_types"),
                    query.get("disaster_importance"),
                ),
                4,
            ),  # 灾种匹配分
            "temporal": round(_temporal_score(query, case), 4),                                          # 时间/季节匹配分
        }
        # 单独记录查询灾种被该历史个例覆盖的比例，便于复合灾害审计和人工复核。
        breakdown["disaster_coverage"] = round(_disaster_coverage_score(query, case), 4)

        # 只对"用户实际提出了要求"的维度做加权平均
        # （用户没说区域就不算区域分，避免 0 分拉低总分）
        active_weights = {key: value for key, value in breakdown.items() if _dimension_requested(query, key)}
        if active_weights:
            # 灾种是业务首要约束，避免全省落区或环流相似把明显不同灾害抬到前面。
            # 结构化召回也使用灾种配置，避免只有后置 LLM 才知道当前灾种最重要的指标。
            weight_sum = sum(float(structured_weights.get(key, 0.0)) for key in active_weights)
            score = sum(float(structured_weights.get(key, 0.0)) * value for key, value in active_weights.items()) / (weight_sum or 1.0)
        else:
            # 用户一个条件都没提 → 结构化分 0，完全靠后面的语义分排序
            score = 0.0

        # 查询明确给出灾种时，标题灾种冲突不能由语义相似度重新抬高。
        # （灾种差太远的直接打骨折，防止后面语义分把完全不对路的个例抬上来）
        if query.get("disaster_types") and breakdown["disaster"] < 0.45:
            score *= 0.35
        # 区域完全不匹配也做降权（但比灾种轻一些，因为语义可能拉回来）
        if query.get("affected_areas") and case.get("affected_areas") and breakdown["area"] == 0:
            score *= 0.5

        # 把结构化分、分数明细、匹配理由附加到个例上。
        # 标题未命中主灾种时保留为低分补充候选，避免候选为空；质量门槛会阻止它进入核心结果。
        if not disaster_gate_passed:
            score *= 0.35

        scored.append({
            **dict(case),
            "structured_score": round(score, 4),
            "score_breakdown": breakdown,
            # 把本次使用的配置透传到后续节点，保证动态维度的来源可追踪。
            "dimension_profile": dimension_profile,
            "disaster_gate_passed": disaster_gate_passed,
            "structured_reasons": _structured_reasons(query, case, breakdown),
        })

    # 按结构化分从高到低排序（同分按 case_id 倒序，保证稳定）
    scored.sort(key=lambda item: (item["structured_score"], item.get("case_id", "")), reverse=True)

    # 取候选数量：个例总数的 30%，但最少 15 个、最多 40 个。
    # 统一保留十五个候选，既给LLM足够比较空间，也保证每次审计能让业务人员复核前十五名。
    count = min(40, max(15, math.ceil(len(cases) * 0.3))) if cases else 0
    return scored[:count]


def add_semantic_scores(
    query: dict[str, Any],
    candidates: list[dict[str, Any]],
    data_store: PgMilvusDataStore,
    embedding_client: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """只在结构化候选的 chunk 内计算语义分，避免语义召回冲掉地区和灾种。

    rebuild 版：structured_recall 拿到候选 case_ids 白名单 → Milvus
    search_chunks 一次混合召回候选内 chunk → 按 case_id 聚合（每例取 top2
    chunk 平均）作为语义分。语义分只是锦上添花，不会把灾种/区域完全不对路
    的个例捞回来。返回 (带语义分的候选列表, 警告列表)。
    """
    warnings: list[str] = []

    # 没有候选或没有查询文本 → 直接返回中性语义分（0 分），不调用模型
    if not candidates or not query.get("query_text"):
        return _with_neutral_semantic(candidates), warnings

    # 获取 embedding 模型名（不同客户端属性名可能不一样，做兼容）
    model = str(getattr(embedding_client, "model", None) or getattr(embedding_client, "model_uid", "unknown"))
    started = perf_counter()

    try:
        # 先检查 embedding 客户端是否可用
        if hasattr(embedding_client, "is_available") and not embedding_client.is_available():
            logger.warning("[SmartCaseMatch][Embedding] 客户端不可用 model=%s", model)
            warnings.append("语义补充不可用，已退化为结构化排序：Embedding 客户端不可用")
            return _with_neutral_semantic(candidates), warnings

        logger.info("[SmartCaseMatch][Embedding] 开始调用 model=%s", model)
        # 调用 embedding 模型，把查询文本转成向量
        vector = embedding_client.embed_query(query["query_text"])
        logger.info(
            "[SmartCaseMatch][Embedding] 调用成功 model=%s dimension=%d elapsed_ms=%.2f",
            model,
            len(vector),
            (perf_counter() - started) * 1000,
        )

        # 在结构化候选的 case_ids 白名单内做 Milvus 混合召回；top_k 按候选数
        # 放大，保证每个候选至少能拿到 2 个代表 chunk 再做平均。
        case_ids = [str(item.get("case_id") or "") for item in candidates]
        chunks = data_store.search_case_chunks(
            query["query_text"],
            vector,
            case_ids,
            top_k=max(30, len(case_ids) * 2),
        )
        hits_by_case: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            hits_by_case.setdefault(str(chunk.get("case_id") or ""), []).append(chunk)

        # 逐个候选个例：取该个例召回 chunk 中相似度最高的 2 个的平均分作为语义分
        updated = []
        for candidate in candidates:
            case_id = str(candidate.get("case_id") or "")
            case_hits = sorted(
                hits_by_case.get(case_id, []),
                key=lambda item: float(item.get("score") or 0.0),
                reverse=True,
            )
            top = case_hits[:2]
            top_scores = [float(item.get("score") or 0.0) for item in top]
            semantic = sum(top_scores) / len(top_scores) if top_scores else 0.0
            updated.append({
                **candidate,
                "semantic_score": round(semantic, 4),                    # 语义相似度分（前2平均）
                "semantic_chunk_ids": [str(item["chunk_id"]) for item in top],  # 最相关的 2 个 chunk ID
                # 多保留少量向量命中供专用 Rerank 精排，不进入最终输出。
                "semantic_hits": [
                    {"chunk_id": str(item["chunk_id"]), "score": round(float(item.get("score") or 0.0), 6)}
                    for item in case_hits[:4]
                ],
                "semantic_available": bool(top_scores),                  # 是否有有效的语义分
            })
        return updated, warnings

    except Exception as exc:
        # embedding 调用失败 → 降级为纯结构化排序，把错误记为警告
        logger.exception("[SmartCaseMatch][Embedding] 调用失败 model=%s error=%s", model, exc)
        warnings.append(f"语义补充不可用，已退化为结构化排序：{exc}")
        return _with_neutral_semantic(candidates), warnings



def fuse_scores(candidates: list[dict[str, Any]], semantic_available: bool | None = None) -> list[dict[str, Any]]:
    """融合结构化分和语义分，语义不可用时不惩罚结构化候选。

    融合公式：retrieval_score = 0.65 * 结构化分 + 0.35 * 语义分
    如果某个个例没有语义分（semantic_available=False），就只用结构化分，
    避免"0 分语义分"把好的结构化候选拉低。
    """
    result = []
    for item in candidates:
        # 判断这个个例是否有有效的语义分（可外部强制指定，也可自动判断）
        semantic_ok = item.get("semantic_available", False) if semantic_available is None else semantic_available
        # 有语义分 → 加权融合；没语义分 → 纯结构化分
        fused = (
            0.65 * float(item.get("structured_score") or 0.0) + 0.35 * float(item.get("semantic_score") or 0.0)
            if semantic_ok else float(item.get("structured_score") or 0.0)
        )
        result.append({**item, "retrieval_score": round(fused, 4)})
    # 按融合后的检索分从高到低排序
    return sorted(result, key=lambda item: (item["retrieval_score"], item.get("case_id", "")), reverse=True)


def _with_neutral_semantic(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """给降级结果补齐语义字段，供后续审计展示。

    当语义检索不可用时（embedding 挂了或没数据），调用此函数给所有候选
    补上语义相关字段的默认空值，保证后续节点不用判空。
    """
    return [
        {
            **item,
            "semantic_score": 0.0,         # 语义分：0
            "semantic_chunk_ids": [],      # 相关 chunk ID：空
            "semantic_hits": [],           # 语义命中详情：空
            "semantic_available": False,   # 语义可用：否
        }
        for item in candidates
    ]


def _dimension_requested(query: dict[str, Any], dimension: str) -> bool:
    """判断用户是否在查询中明确指定了某个维度的条件。

    区域 → 看 affected_areas 是否有值
    灾种 → 看 disaster_types 是否有值
    时间 → 看 months 是否有值
    """
    return bool({"area": query.get("affected_areas"), "disaster": query.get("disaster_types"), "temporal": query.get("months")}.get(dimension))


def _area_score(query_areas: list[str], case_areas: list[str]) -> float:
    """计算地区覆盖率和 Jaccard，并对全省泛化个例做上限约束。

    打分逻辑：
    - coverage（覆盖率）：查询的地区中有多少被个例覆盖到了（查了 3 个市都中了 = 100%）
    - jaccard（杰卡德系数）：交集/并集，衡量两个集合整体的相似度
    - 两个指标加权：覆盖率更重要（0.65），jaccard 次之（0.35）
    特殊处理：
    - 个例是"全省"但用户只查局部 → 打上限（最高 0.68），避免全省个例永远排第一
    - 个例是具体地市且有分 → 小幅加分（+0.08），精确匹配优先
    """
    if not query_areas:
        return 0.0
    # 把查询区域和个例区域都展开为具体地市集合（"晋北"→"大同,朔州,忻州"）
    query_set = _expand_areas(query_areas, treat_shanxi_as_all=True)
    case_set = _expand_areas(case_areas)
    if not query_set or not case_set:
        return 0.0
    # 覆盖率：查询的地市中有多少被命中（用户视角：我关心的地方覆盖了多少）
    coverage = len(query_set & case_set) / len(query_set)
    # Jaccard 系数：交集/并集（整体视角：两个区域有多相似）
    jaccard = len(query_set & case_set) / len(query_set | case_set)
    # 加权求和
    score = 0.65 * coverage + 0.35 * jaccard
    # 个例是全省级但用户只查局部 → 上限 0.68，防止全省个例霸榜
    if _is_province_wide(case_areas) and not _is_province_wide(query_areas, treat_shanxi_as_all=True):
        score = min(score, 0.68)
    # 个例是具体地市且得分大于 0 → 小幅加 0.08，精确匹配比泛化匹配好
    elif score > 0 and not _is_province_wide(case_areas):
        score = min(1.0, score + 0.08)
    return score


def _disaster_score(
    query_types: list[str],
    case: dict[str, Any],
    primary_types: list[str] | None = None,
    secondary_types: list[str] | None = None,
    disaster_importance: dict[str, Any] | None = None,
) -> float:
    """计算灾种匹配得分。

    对每个查询灾种分别打分（取平均）：
    - 个例标题里直接出现这个灾种 → 1.0（最强信号）
    - 标题里出现同一家族的相关灾种 → 0.85
    - 个例灾种标签里有这个灾种 → 0.72
    - 灾种标签里有部分同家族的 → 按比例给 0.62 以下的分
    特殊处理：个例标题明确是其他灾种时，上限 0.35（防止正文标签误判）
    """
    if not query_types:
        return 0.0
    title = str(case.get("title") or "")
    case_types = [str(item) for item in case.get("disaster_types") or []]
    # 标题中出现的所有灾种关键词（用于判断标题级别的冲突）。
    title_terms = [term for term in TITLE_DISASTER_TERMS if term in title]

    importance = disaster_importance or {}
    default_weight = 1.0 / len(query_types)
    weighted_scores = []
    for term in query_types:
        family = DISASTER_FAMILY.get(term, (term,))
        if term in title:
            score = 1.0
        elif any(value in title for value in family):
            score = 0.85
        elif term in case_types:
            # 仅有标准标签属于弱证据，不能和标题命中等价。
            score = 0.48
        else:
            related_count = sum(1 for value in family if value in case_types)
            score = related_count / len(family) * 0.35
        item = importance.get(term) if isinstance(importance, dict) else None
        weight = float(item.get("weight") or default_weight) if isinstance(item, dict) else default_weight
        weighted_scores.append((score, weight))
    weight_sum = sum(weight for _, weight in weighted_scores) or 1.0
    result = sum(score * weight for score, weight in weighted_scores) / weight_sum

    # 把查询灾种展开成家族集合，用于判断标题是否完全跑题
    query_family = {value for term in query_types for value in DISASTER_FAMILY.get(term, (term,))}
    # 标题明确为其他灾种时，对正文误抽出的宽泛灾种标签做上限约束。
    # （标题说"暴雪"，正文标签有"大风"，不能算高度相关）
    if title_terms and not any(term in query_family for term in title_terms):
        result = min(result, 0.35)
    return result

def _disaster_coverage_score(query: dict[str, Any], case: dict[str, Any]) -> float:
    """计算历史个例覆盖了多少查询灾种，权重来自用户原文而不是灾种类别常量。"""
    query_types = [str(value) for value in query.get("disaster_types") or []]
    if not query_types:
        return 0.0
    importance = query.get("disaster_importance") or {}
    title = str(case.get("title") or "")
    case_types = {str(value) for value in case.get("disaster_types") or []}
    default_weight = 1.0 / len(query_types)
    covered = 0.0
    total = 0.0
    for term in query_types:
        item = importance.get(term) if isinstance(importance, dict) else None
        weight = float(item.get("weight") or default_weight) if isinstance(item, dict) else default_weight
        family = DISASTER_FAMILY.get(term, (term,))
        if any(value in title for value in family) or term in case_types:
            covered += weight
        total += weight
    return covered / (total or 1.0)


def _has_strong_disaster_match(query: dict[str, Any], case: dict[str, Any]) -> bool:
    """判断个例标题是否明确属于用户请求的灾种家族。

    标准化标签可能来自正文中的次要描述，因此核心准入优先使用标题；
    这样任意灾种查询都不会仅因个例正文偶然提到一次相关词就误收无关过程。
    """
    query_types = query.get("disaster_types") or []
    importance = query.get("disaster_importance") or {}
    title = str(case.get("title") or "")
    title_terms = [term for term in TITLE_DISASTER_TERMS if term in title]
    matched_weight = 0.0
    total_weight = 0.0
    default_weight = 1.0 / len(query_types) if query_types else 0.0
    for term in query_types:
        item = importance.get(term) if isinstance(importance, dict) else None
        weight = float(item.get("weight") or default_weight) if isinstance(item, dict) else default_weight
        total_weight += weight
        family = DISASTER_FAMILY.get(str(term), (str(term),))
        if any(value in title for value in family):
            matched_weight += weight
    # 复合灾害标题覆盖四分之一以上查询权重即可进入候选，后续仍由覆盖率和专业维度精排。
    return bool(title_terms and matched_weight / (total_weight or 1.0) >= 0.25)


def _temporal_score(query: dict[str, Any], case: dict[str, Any]) -> float:
    """计算时间/季节匹配得分。

    主分：月份距离（环形，12 月和 1 月只差 1）
      同月 → 1.0，差 1 月 → 0.72，差 2 月 → 0.5，差 3 月 → 0.3，更远 → 0.12
    附加：过程时长相似度（最多贡献 0.15 的权重）
      时长越接近，得分越高
    """
    if not query.get("months"):
        return 0.0
    # 从个例的日期范围、标题、PDF 名中提取月份
    case_months = _months_from_text(" ".join([str(case.get("date_range") or ""), str(case.get("title") or ""), str(case.get("source_pdf") or "")]))
    if not case_months:
        return 0.0

    # 计算最小月份距离（环形：12月到1月只差 1，不是 11）
    month_distance = min(min(abs(left - right), 12 - abs(left - right)) for left in query["months"] for right in case_months)
    # 按距离查表给分
    score = {0: 1.0, 1: 0.72, 2: 0.5, 3: 0.3}.get(month_distance, 0.12)

    # 过程时长相似度（如果两边都能算出天数）
    query_duration = _duration_days(query.get("start_date"), query.get("end_date"))
    case_duration = _duration_from_text(str(case.get("date_range") or ""))
    if query_duration and case_duration:
        # 月份分占 85%，时长相似度占 15%
        score = 0.85 * score + 0.15 * max(0.0, 1 - abs(query_duration - case_duration) / max(query_duration, case_duration))
    return score


def _structured_reasons(query: dict[str, Any], case: dict[str, Any], breakdown: dict[str, float]) -> list[str]:
    """根据各维度得分生成人类可读的匹配理由文案，供前端展示。"""
    reasons = []
    # 区域维度：高分/低分各对应一句话
    if breakdown["area"] >= 0.7:
        reasons.append("影响区域与历史个例有较高地市重合")
    elif breakdown["area"] > 0:
        reasons.append("影响区域存在部分重合或区域泛化匹配")
    # 灾种维度
    if breakdown["disaster"] >= 0.7:
        reasons.append("灾害类型高度相关")
    elif breakdown["disaster"] > 0:
        reasons.append("灾害类型存在相关性")
    # 时间维度
    if breakdown["temporal"] >= 0.7:
        reasons.append("发生月份接近，季节背景相似")
    elif breakdown["temporal"] > 0:
        reasons.append("发生季节存在一定相似性")
    # 一个维度都没命中 → 给一条兜底说明
    return reasons or ["结构化条件信息有限，保留作为补充候选"]
