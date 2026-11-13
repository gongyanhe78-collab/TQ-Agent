"""PG 子 Agent 统一导出。"""

from .agent import PGAgent
from .agent_card import PG_AGENT_CARD
from .strategies import (
    METRIC_ALIASES,
    DISASTER_ALIASES,
    REGION_ALIASES,
    LOCATION_QUESTION_TERMS,
    complete_slots,
    pick_rewrite_strategy,
    apply_rewrite,
)

__all__ = [
    "PGAgent",
    "PG_AGENT_CARD",
    "METRIC_ALIASES",
    "DISASTER_ALIASES",
    "REGION_ALIASES",
    "LOCATION_QUESTION_TERMS",
    "complete_slots",
    "pick_rewrite_strategy",
    "apply_rewrite",
]
