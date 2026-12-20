"""Deep Agents 子 Agent 声明式规格与工具白名单绑定。"""

from __future__ import annotations

from typing import Any

from app.agents.harness.repeat_guard import RepeatCallGuardMiddleware
from app.agents.harness.runtime_tools import build_runtime_tools
from app.agents.smart_case_match.schemas import (
    SMART_CASE_MATCH_DESCRIPTION,
    SmartCaseMatchStructuredReply,
)
from app.core.config import Settings


def build_subagent_specs(
    settings: Settings,
    tools: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """构建 3 个存储子 Agent 的声明式规格（isolated 隔离 + 工具白名单）。

    参数说明：
        settings: 项目配置。
        tools: langchain tools；为空时自动注册白名单工具。
    返回：
        deepagents SubAgent TypedDict 列表：pg_agent / milvus_agent / object_agent。
        每个子 Agent 只暴露自己的只读工具，防止越权检索/取图。
    """
    runtime_tools = tools if tools is not None else build_runtime_tools(settings)
    by_name = {tool.name: tool for tool in runtime_tools}
    return [
        {
            "name": "pg_agent",
            "description": (
                "PostgreSQL 结构化检索与计数子 Agent：负责按灾种/区域/年份/日期/指标"
                "条件检索个例（pg_find_cases）或统计次数（pg_count_cases，返回 total 与分组）。"
                "不检索原文、不取图件。"
            ),
            "system_prompt": (
                "你是 PostgreSQL 结构化检索与计数子 Agent。"
                "只能使用 pg_find_cases 检索个例、pg_count_cases 统计次数。"
                "计数必须直接引用 pg_count_cases 返回的 total 与 groups，不要自行估算。"
                "未提及灾种/区域/指标时对应参数传空（空列表表示不限制），不要自行枚举。"
                "pg_count_cases 返回 window_total / suggested_missing_disasters 时，"
                "先核对 total 与 window_total，漏了灾种就补全后再统计。"
            ),
            "tools": [by_name["pg_find_cases"], by_name["pg_count_cases"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=2, agent_label="pg_agent")],
            "mode": "isolated",
        },
        {
            "name": "milvus_agent",
            "description": (
                "Milvus 原文混合检索子 Agent：负责按问题语义检索 PDF 原文文本块"
                "（稠密+稀疏混合 + RRF + rerank），可接收 case_ids 白名单缩小范围。"
                "不做统计、不取图件。"
            ),
            "system_prompt": (
                "你是 Milvus 原文检索子 Agent。只能使用 milvus_search_chunks 检索文本块。"
                "若上下文给了 case_ids 白名单，务必传给 milvus_search_chunks 以缩小范围。"
                "收敛规则：同一工具同一参数禁止重复调用；每次调用前先说明本次与上次有何不同"
                "（新关键词/新 case_ids/上次缺什么），否则视为无效调用；"
                "检索结果已足够支撑回答时立即停止调用并给出结论，最多检索 3 次。"
            ),
            "tools": [by_name["milvus_search_chunks"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=4, agent_label="milvus_agent", stop_when_useful=True)],
            "mode": "isolated",
        },
        {
            "name": "smart_case_match_agent",
            "description": SMART_CASE_MATCH_DESCRIPTION,
            "system_prompt": (
                "你是相似个例匹配子 Agent。只能使用 smart_case_match_search 工具。"
                "任务明确要求执行相似个例匹配时，第一轮就直接调用 smart_case_match_search"
                "（一次调用即可拿到完整结果），不要先输出解释文字、不要询问、不要复述任务。"
                "触发场景：用户给出一个【当前/新发生的灾害过程】（实况/环流/强度描述，"
                "可能不在知识库时间范围内）并要求分析、预警、预报或历史参考时调用；"
                "如“实况+帮我分析一下并作出预警”“像历史上哪次”“有没有类似过程”。"
                "统计/计数类问题（如“几次/多少”）不调用。"
                "多轮追问时：条件变化（新的灾种/区域/日期）就带上新条件重新调用；"
                "只问“为什么选第几个/解释一下”时携带 previous_results 与 follow_up，"
                "不重跑全管线。同一参数禁止重复调用。"
                "【结构化输出要求】调用 smart_case_match_search 拿到 JSON 结果后，"
                "在最终回答中按响应格式输出：report 字段只写【一句话中文结论】"
                "（≤100 字，直接概述匹配结论与最高风险点），禁止展开、禁止逐条重写"
                "Top3 明细（标题/日期/相似度/理由/参考经验/关键差异全部由 matched_cases"
                "结构化字段承载）；matched_cases / forecast_summary / forecast_tips /"
                "warnings 四个字段必须从工具返回的 JSON 中【原样拷贝】，禁止改写、"
                "遗漏或自行编造。"
            ),
            "tools": [by_name["smart_case_match_search"]],
            "response_format": SmartCaseMatchStructuredReply,
            "middleware": [RepeatCallGuardMiddleware(max_rounds=2, agent_label="smart_case_match_agent")],
            "mode": "isolated",
        },
        {
            "name": "object_agent",
            "description": (
                "图件装配子 Agent：负责按个例与灾种读取图件元数据并生成访问 URL"
                "（object_lookup_images）。不做检索与计数。"
            ),
            "system_prompt": (
                "你是图件装配子 Agent。只能使用 object_lookup_images 读取图件。"
                "按给定 case_ids 与灾种返回图件清单与访问 URL。"
                "收敛规则：一次调用即可覆盖全部 case_ids；不要对同一 case_ids 重复调用；"
                "结果已取得时立即给出清单与访问 URL。"
            ),
            "tools": [by_name["object_lookup_images"]],
            "middleware": [RepeatCallGuardMiddleware(max_rounds=3, agent_label="object_agent")],
            "mode": "isolated",
        },
    ]
