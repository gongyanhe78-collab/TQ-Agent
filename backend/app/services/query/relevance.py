"""知识库相关性判定：判断问题是否属于本地气象灾害个例知识库领域。

分两层：
    1. 规则层（免费、快）：命中领域特征词 → related；命中明确库外信号
       （非山西地点实时天气、通用话题）→ unrelated；其余 → uncertain；
    2. LLM 层（语义兜底）：仅 uncertain 时调用，输出 {relevant, confidence, reason}；
       失败/低置信 → 保守放行 related（避免把库内问题错误丢给联网搜索）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from app.domain.taxonomy import (
    AREA_ALIASES,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
)
from app.core.langfuse import child_trace_scope, update_observation


@dataclass(frozen=True)
class RelevanceDecision:
    """相关性判定结果。

    参数说明：
        verdict: related=与知识库相关走 KB；unrelated=无关走联网搜索；
            uncertain=未决（调用方按保守策略处理）。
        confidence: 0~1 置信度。
        reason: 判定依据（一句话）。
        source: 判定来源（rule/llm/rule_fallback）。
    """

    verdict: Literal["related", "unrelated", "uncertain"]
    confidence: float
    reason: str
    source: Literal["rule", "llm", "rule_fallback"]


# 领域特征词：命中任一即视为与本地知识库相关（高置信）。
_KB_DOMAIN_TERMS: tuple[str, ...] = (
    *SHANXI_CITIES,
    *PROVINCE_ALIASES,
    *AREA_ALIASES.keys(),
    *STANDARD_DISASTER_TYPES,
    *(meta[0] for meta in METRIC_DEFINITIONS.values()),
    # 业务/主题词（不含过于泛化的"天气/分析"等，避免误伤开放域天气问句）。
    "个例", "灾害", "天气过程", "过程", "实况", "环流", "冷空气",
    "暖湿气流", "副高", "切变线", "雷达", "云图", "图件", "相似",
    "类似", "像哪次", "像不像", "重演", "预警", "预报", "统计",
    "几次", "多少次", "多少起", "降雨", "雨量", "毫米", "站点",
    "观测站", "降水", "降雪", "雨雪", "汛", "防灾", "应急预案",
    "研判", "气象", "山西",
)

# 非山西城市/地点（用于"XX 天气怎么样"类库外问句识别）。
_OTHER_LOCATIONS: tuple[str, ...] = (
    "北京", "上海", "广州", "深圳", "重庆", "天津", "成都", "杭州",
    "南京", "西安", "武汉", "长沙", "郑州", "青岛", "大连", "沈阳",
    "长春", "哈尔滨", "呼和浩特", "乌鲁木齐", "拉萨", "西宁", "兰州",
    "贵阳", "昆明", "南宁", "海口", "福州", "厦门", "南昌", "合肥",
    "济南", "石家庄", "全国", "华北", "东北", "西北", "江南", "华南",
    "河南", "河北", "山东", "陕西", "内蒙古",
)

# 通用话题词：命中即视为与气象知识库无关。
_OFFTOPIC_TOPIC_TERMS: tuple[str, ...] = (
    "股票", "基金", "汇率", "油价", "黄金", "新闻", "电影", "电视剧",
    "小说", "菜谱", "美食", "旅游攻略", "明星", "体育", "游戏", "房价",
    "就业", "考试", "历史事件", "百科", "科普",
)

# 库外天气问句：今天/明天 + 天气，或非山西城市 + 天气（已先排除领域词命中）。
_WEATHER_WHEN_RE = re.compile(
    r"(今天|明天|后天|昨天|昨日|今日|明日|昨晚|今晚|周末|下周|未来几天|现在)"
    r".{0,15}(天气|气温|温度|下雨|下雪|有雨|有雪|晴天|阴天|降温|升温)"
)
_OTHER_LOCATION_WEATHER_RE = re.compile(
    r"(?:" + "|".join(_OTHER_LOCATIONS) + r")(?:的)?(天气|气温|预报|会下雨吗|冷不冷|热不热|多少度)"
)


def _rule_verdict(text: str) -> RelevanceDecision | None:
    """规则层判定；未决返回 None。"""
    for term in _KB_DOMAIN_TERMS:
        if term in text:
            return RelevanceDecision(
                verdict="related", confidence=0.95,
                reason=f"命中知识库领域特征词：{term}", source="rule",
            )
    if any(term in text for term in _OFFTOPIC_TOPIC_TERMS):
        return RelevanceDecision(
            verdict="unrelated", confidence=0.9,
            reason="命中通用话题词，与气象知识库无关", source="rule",
        )
    if _OTHER_LOCATION_WEATHER_RE.search(text):
        return RelevanceDecision(
            verdict="unrelated", confidence=0.9,
            reason="非山西地点天气/预报问句，属于开放域实时信息", source="rule",
        )
    if _WEATHER_WHEN_RE.search(text):
        return RelevanceDecision(
            verdict="unrelated", confidence=0.85,
            reason="时间性天气问句且无知识库特征词，属于开放域实时信息", source="rule",
        )
    return None


_LLM_SYSTEM_PROMPT = (
    "你是气象个例知识库的“相关性裁判”，只判断用户问题是否属于本库领域，不回答业务。\n"
    "本库内容：山西省气象灾害历史个例（暴雨/寒潮/大风/降雪/沙尘/高温等）、历史统计、"
    "相似个例匹配、图件资料、库内预报研判。\n"
    "只输出 JSON：{\"relevant\": true或false, \"confidence\": 0到1, \"reason\": \"一句话依据\"}。\n"
    "例子：\n"
    " Q: 2025年山西7月发生几次暴雨？ -> {\"relevant\": true, \"confidence\": 0.99, \"reason\": \"库内历史统计\"}\n"
    " Q: 今天重庆天气怎么样？ -> {\"relevant\": false, \"confidence\": 0.98, \"reason\": \"库外实时天气\"}\n"
    " Q: 台风是怎么形成的？ -> {\"relevant\": false, \"confidence\": 0.85, \"reason\": \"通用气象常识，非本库\"}\n"
    " Q: 昨天晋城下的雨有多大？ -> {\"relevant\": true, \"confidence\": 0.95, \"reason\": \"山西地市实况\"}"
)


def _llm_verdict(question: str, chat: Any, supervisor_model: str) -> RelevanceDecision | None:
    """LLM 语义判定；调用失败/解析失败返回 None（调用方保守处理）。"""
    try:
        with child_trace_scope(
            name="relevance.llm_classify", as_type="chain",
            input={"question": question},
        ) as span:
            result = chat.chat(
                messages=[
                    {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=0.0,
                model=supervisor_model or None,
            )
            text = str(result.get("content") or "").strip()
            payload = json.loads(text)
            relevant = bool(payload.get("relevant"))
            confidence = float(payload.get("confidence") or 0.0)
            reason = str(payload.get("reason") or "LLM 语义判断")[:120]
            update_observation(span, output={
                "relevant": relevant, "confidence": confidence, "reason": reason,
            })
            if relevant:
                return RelevanceDecision(
                    verdict="related", confidence=confidence,
                    reason=reason, source="llm",
                )
            # 无关且高置信才放行联网；低置信保守放行 KB。
            if confidence >= 0.8:
                return RelevanceDecision(
                    verdict="unrelated", confidence=confidence,
                    reason=reason, source="llm",
                )
            return RelevanceDecision(
                verdict="related", confidence=confidence,
                reason=f"{reason}（LLM 低置信，保守走知识库）", source="rule_fallback",
            )
    except Exception:
        return None


def classify_kb_relevance(
    question: str,
    chat: Any | None = None,
    supervisor_model: str = "",
) -> RelevanceDecision:
    """判定问题是否与本地气象知识库相关。

    参数说明：
        question: 用户原始问题。
        chat: DashScopeChatClient 或兼容对象；为空时不做 LLM 兜底。
        supervisor_model: LLM 兜底使用的模型名（主 Agent 模型）。
    返回：
        RelevanceDecision（rule/llm/rule_fallback 三种来源）。
    """
    text = str(question or "").strip()
    if not text:
        return RelevanceDecision(
            verdict="related", confidence=0.5,
            reason="空问题按相关处理，走知识库兜底", source="rule_fallback",
        )
    rule = _rule_verdict(text)
    if rule is not None:
        return rule
    # 规则未决 → LLM 兜底；失败/无客户端 → 保守放行 KB。
    if chat is not None:
        try:
            available = chat.is_available()
        except Exception:
            available = False
        if available:
            llm = _llm_verdict(text, chat, supervisor_model)
            if llm is not None:
                return llm
    return RelevanceDecision(
        verdict="related", confidence=0.55,
        reason="规则未决且 LLM 不可用/失败，保守走知识库（空结果将升级联网）",
        source="rule_fallback",
    )


__all__ = ["RelevanceDecision", "classify_kb_relevance"]
