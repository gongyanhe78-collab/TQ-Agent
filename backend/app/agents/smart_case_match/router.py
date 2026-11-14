"""相似个例匹配 FastAPI 路由（Phase 1 同步接口）。"""
from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from app.agents.smart_case_match.agent import SmartCaseMatchAgent
from app.agents.smart_case_match.schemas import SmartCaseMatchRequest, SmartCaseMatchResponse

router = APIRouter(prefix="/api/smart-case-match", tags=["smart-case-match"])

# 进程级懒加载单例，避免每请求重建 PG/Milvus 连接。
_agent: SmartCaseMatchAgent | None = None
_agent_lock = threading.Lock()


def _get_agent(request: Request) -> SmartCaseMatchAgent:
    """从 app.state.container 取依赖并懒加载单例 Agent。"""
    global _agent
    with _agent_lock:
        if _agent is not None:
            return _agent
        container = getattr(request.app.state, "container", None)
        settings = getattr(container, "settings", None) or request.app.state.settings
        _agent = SmartCaseMatchAgent(settings)
        return _agent


@router.post("/search", response_model=SmartCaseMatchResponse)
def search(request: SmartCaseMatchRequest, agent: SmartCaseMatchAgent = Depends(_get_agent)) -> SmartCaseMatchResponse:
    """同步完整匹配：给定新灾害过程，返回相似度最高的 3 个历史个例。"""
    try:
        return agent.run(request)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"相似个例匹配失败：{exc}") from exc


@router.get("/health")
def health(agent: SmartCaseMatchAgent = Depends(_get_agent)) -> dict[str, Any]:
    """数据源与模型就绪状态。"""
    return agent.health()