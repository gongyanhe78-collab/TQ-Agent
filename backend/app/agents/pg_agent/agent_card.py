"""PG 子 Agent 的 AgentCard：暴露给主 Agent / LLM 的能力描述。"""

from __future__ import annotations

from app.agents.protocol import AgentCard

PG_AGENT_CARD = AgentCard(
    agent_id="pg_agent",
    display_name="PostgreSQL 结构化检索子 Agent",
    description="按灾种/区域/时间/指标结构化过滤个例并装载权威事实"
                "（含指标 location/occurred_on/stat_count）。",
    capabilities=(
        "结构化过滤：灾种/区域/年份/日期/指标阈值",
        "装载权威事实：灾种、区域、指标（含 location）、预警",
        "内部反思：槽位补全（别名映射）与检索重写（≤2 轮）",
    ),
    tools=("pg_find_cases", "pg_load_cases_by_ids"),
    budget_hint=2,
    input_schema=(
        "context.slots: {disasters, regions, year, dates, metrics, location_question}"
    ),
    output_schema=(
        "evidence.cases: [{case_id, case_code, title, dates, disasters, regions, "
        "metrics: [{name, value, location, occurred_on, stat_count, source_text}]}]"
    ),
    examples=(
        "正例：问题“2025 年 7 月高温多少度” → pg_find_cases({disasters:['高温'], year:2025, metrics:['temp_max']})",
        "反例：问题“最大值出现在哪个站” → 不应只查 PG，应返回 suggested_next=milvus_agent",
    ),
)
