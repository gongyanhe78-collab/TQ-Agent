"""Milvus 子 Agent 的 AgentCard：暴露给主 Agent / LLM 的能力描述。"""

from __future__ import annotations

from app.agents.protocol import AgentCard

MILVUS_AGENT_CARD = AgentCard(
    agent_id="milvus_agent",
    display_name="Milvus 文本混合检索子 Agent",
    description="在文本块向量库中做稠密+稀疏混合检索（RRF + rerank），"
                "提供原文细节（如“最大值出现在永济蒲津渡”）。",
    capabilities=(
        "稠密 COSINE + 稀疏 BM25 + RRF 融合检索",
        "支持 PG case_ids 白名单过滤（两阶段检索核心）",
        "内部反思：查询文本重写（补灾种词/年份）后重试（≤2 轮）",
    ),
    tools=("milvus_search_chunks",),
    budget_hint=2,
    input_schema=(
        "context: {question, embedding(可选), case_ids(白名单|None), top_k}"
    ),
    output_schema=(
        "evidence.chunks: [{chunk_id, case_id, case_code, chunk_type, title, text, score}]"
    ),
    examples=(
        "正例：问题“最大值出现在哪个站”且 PG 已定位 case_ids → "
        "milvus_search_chunks({question, case_ids:[...], top_k:5})",
        "反例：纯统计数值问题不应调用本 Agent（先走 pg_agent）",
    ),
)
