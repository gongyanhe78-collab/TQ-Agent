"""主 Agent（Supervisor）的 AgentCard：供前端/日志展示其调度能力。"""

from __future__ import annotations

from app.agents.protocol import AgentCard

SUPERVISOR_AGENT_CARD = AgentCard(
    agent_id="supervisor",
    display_name="Supervisor 主 Agent",
    description="双层 ReAct 调度：快速路径 + 串行升级（PG → Milvus → Object）"
                "+ 早停 + 预算控制 + 降级回确定性管线。",
    capabilities=(
        "意图/槽位解析（规则优先，别名契约补全）",
        "证据充分性规则判定（早停，不靠 LLM 拍脑袋）",
        "串行调度三个存储子 Agent，预算硬控",
        "最终答案合成（主模型 + 引用约束）",
    ),
    tools=("pg_find_cases", "milvus_search_chunks", "object_lookup_images"),
    budget_hint=5,
    input_schema="question + 可选 filters + top_k",
    output_schema=(
        "answer + cases/chunks/images + citations + agent_runs + "
        "slots + termination_reason + budget"
    ),
    examples=(
        "正例：地点问句且 PG 指标缺 location → 升级 Milvus 拿原文站点细节",
        "反例：纯统计数值问题 → 快速路径直接回答，不进入 agent 循环",
    ),
)
