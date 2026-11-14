"""运行期多智能体层：Supervisor 主 Agent + 三个存储子 Agent + A2A 协议。

按 Agent 划分目录：
- supervisor/  主 Agent（单独文件夹，后期配置/策略可继续放这里）
- pg_agent/    PostgreSQL 结构化检索子 Agent
- milvus_agent/ Milvus 文本混合检索子 Agent
- object_agent/ 对象存储图件装配子 Agent（纯规则）
- protocol/    A2A 进程内协议（AgentCard / Task / Result / 注册表）
- tools/       确定性工具层（暴露给子 Agent 调用）
- harness/     Deep Agents 运行时适配
- smart_case_match/  相似个例匹配子 Agent（独立只读管线，固定 top3）
"""

from __future__ import annotations

from app.agents.protocol import register_cards
from app.agents.pg_agent import PG_AGENT_CARD
from app.agents.milvus_agent import MILVUS_AGENT_CARD
from app.agents.object_agent import OBJECT_AGENT_CARD
from app.agents.supervisor import SUPERVISOR_AGENT_CARD
from app.agents.smart_case_match.agent_card import SMART_CASE_MATCH_AGENT_CARD

# 模块加载时注册全部子 Agent 卡片，主 Agent 据此做调度决策。
register_cards(
    PG_AGENT_CARD,
    MILVUS_AGENT_CARD,
    OBJECT_AGENT_CARD,
    SUPERVISOR_AGENT_CARD,
    SMART_CASE_MATCH_AGENT_CARD,
)
