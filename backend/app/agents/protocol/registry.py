"""A2A 协议：子 Agent 注册表，主 Agent 据此做调度决策。"""

from __future__ import annotations

from .agent_card import AgentCard

# 内置子 Agent 卡片（进程内注册，避免每次请求动态发现）。
BUILTIN_AGENT_CARDS: tuple[AgentCard, ...] = ()


def register_cards(*cards: AgentCard) -> tuple[AgentCard, ...]:
    """注册子 Agent 卡片，返回注册后的全部卡片元组。

    参数说明：
        cards: 待注册的 AgentCard 列表。
    返回：
        与内置卡片合并后的完整卡片元组。
    """
    global BUILTIN_AGENT_CARDS
    merged: list[AgentCard] = list(BUILTIN_AGENT_CARDS)
    for card in cards:
        if not any(existing.agent_id == card.agent_id for existing in merged):
            merged.append(card)
    BUILTIN_AGENT_CARDS = tuple(merged)
    return BUILTIN_AGENT_CARDS


def get_agent_card(agent_id: str) -> AgentCard | None:
    """按 agent_id 查询子 Agent 卡片。

    参数说明：
        agent_id: 目标子 Agent 标识。
    返回：
        AgentCard；未注册返回 None。
    """
    return next(
        (card for card in BUILTIN_AGENT_CARDS if card.agent_id == agent_id),
        None,
    )


def all_agent_cards() -> tuple[AgentCard, ...]:
    """返回全部已注册子 Agent 卡片（供主 Agent 构造调度提示）。"""
    return BUILTIN_AGENT_CARDS
