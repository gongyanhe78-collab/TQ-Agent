"""Object 子 Agent 的 AgentCard：暴露给主 Agent / LLM 的能力描述。"""

from __future__ import annotations

from app.agents.protocol import AgentCard

OBJECT_AGENT_CARD = AgentCard(
    agent_id="object_agent",
    display_name="对象存储图件装配子 Agent",
    description="按个例与灾种读取图件元数据并生成 SeaweedFS 短期访问 URL。",
    capabilities=(
        "图件元数据查询（PG image_metadata）",
        "预签名 URL 生成（SeaweedFS 对象存储）",
        "纯规则执行，无 LLM / 无反思循环",
    ),
    tools=("object_lookup_images",),
    budget_hint=0,
    input_schema="context: {case_ids, disasters(可选), max_images}",
    output_schema="evidence.images: [{image_id, case_id, image_type, caption, url}]",
    examples=(
        "正例：问题涉及图件/快照时 → object_lookup_images({case_ids:[...], max_images:8})",
        "反例：纯数值问题无需图件，不应调用本 Agent",
    ),
)
