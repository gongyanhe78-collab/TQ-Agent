"""相似个例匹配子 Agent 的能力描述卡片（主 Agent 调度决策用）。"""
from __future__ import annotations

from app.agents.protocol.agent_card import AgentCard

SMART_CASE_MATCH_AGENT_CARD = AgentCard(
    agent_id="smart_case_match_agent",
    display_name="相似个例匹配子 Agent",
    description=(
        "仅当用户描述的是【不在知识库中的当前/新发生灾害过程】"
        "（实况/环流/强度描述，知识库预检未命中、问题无具体库内日期锚点）"
        "并要求分析、预警、预报或参考时，才从历史个例库中选出相似度最高的 "
        "3 个历史个例，输出匹配理由、逐例参考经验、关键差异、历史证据与"
        "跨个例综合预报/预警提示。"
        "若该过程已在知识库预检命中（如用户给出库内已有具体日期/个例名称），"
        "不要调用本 Agent，直接做库内分析。"
        "触发场景：当前/新过程实况描述 + 帮我分析 / 作出预警 / 怎么做预报 / "
        "有没有类似过程 / 像哪次 / 历史参考。"
    ),
    capabilities=(
        "结构化召回（灾种/区域/时间三维）+ 候选内语义补充 + Rerank + LLM 近分微调",
        "固定返回 top3（相似度最高 3 个）",
        "逐例参考提炼（证据 chunk 绑定校验）与跨个例综合研判",
        "证据图片（对象存储预签名 URL）与历史预警",
        "自包含只读管线：内部直连 PG/Milvus/对象存储，不与其他子 Agent 通信",
        "多轮追问：携带 previous_results + follow_up 时可解释上次结果或改条件重跑",
    ),
    tools=("smart_case_match_search",),
    budget_hint=4,
    input_schema=(
        "process_name / start_date / end_date / disaster_types / affected_areas / "
        "observation_description / circulation_description / intensity_description / "
        "raw_query + previous_results(可选, 上次匹配结果) + follow_up(可选, 追问文本)"
    ),
    output_schema=(
        "matched_cases(≤3): [{rank, case_id, title, dates, disasters, regions, "
        "retrieval_score, score_breakdown, match_reasons, key_references, "
        "key_differences, similarities, historical_warnings, evidence_images}] + "
        "forecast_summary + forecast_tips + warnings"
    ),
    examples=(
        "正例①：用户给出当前灾害实况（如“昨日晋东南极端暖区暴雨……帮我分析一下并作出预警”）"
        "→ 需要历史相似个例参考，调用 smart_case_match_agent",
        "正例②：用户问“这次晋南强降水过程像历史上哪几次”“有没有类似 2025-07 的过程可参考”"
        "→ 调用 smart_case_match_agent",
        "反例：用户只问“2025 年 1 月有几次灾害”这类统计/计数问题 → 不调用，走 pg_count_cases",
    ),
)