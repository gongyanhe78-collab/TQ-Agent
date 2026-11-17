"""失败运行重放服务：按原会话重新执行 failed AgentRun。"""

from __future__ import annotations

from typing import Any


def list_failed_runs(session_store: Any, *, limit: int = 50) -> list[dict[str, Any]]:
    """列出当前用户会话中的 failed 运行。

    参数说明：
        session_store: 当前用户隔离的 SqlAlchemySessionStore。
        limit: 最多返回条数。
    返回：
        运行编号、会话编号、问题与创建时间摘要。
    """
    result: list[dict[str, Any]] = []
    for session in session_store.list_sessions():
        session_id = str(session.get("session_id") or "")
        if not session_id:
            continue
        for run in session_store.list_agent_runs(session_id):
            if str(run.get("status") or "") != "failed":
                continue
            result.append({
                "run_id": str(run.get("run_id") or ""),
                "session_id": str(run.get("session_id") or ""),
                "question": str(run.get("question") or ""),
                "created_at": str(run.get("created_at") or ""),
            })
            if len(result) >= max(1, int(limit)):
                return result
    return result


def replay_failed_run(
    session_store: Any,
    supervisor: Any,
    run_id: str,
    *,
    user_id: str,
) -> dict[str, Any]:
    """重放一个 failed 运行并复用原会话。

    参数说明：
        session_store: 当前用户隔离的会话仓储。
        supervisor: 提供 answer() 的 SupervisorAgent。
        run_id: 待重放运行编号。
        user_id: 运行所属用户。
    返回：
        重放摘要；不存在、非 failed 或会话缺失时返回 skipped。
    """
    run = session_store.get_agent_run_by_id(str(run_id))
    if run is None:
        return {"run_id": run_id, "skipped": True, "reason": "运行不存在"}
    status = str(run.get("status") or "")
    if status != "failed":
        return {
            "run_id": run_id,
            "skipped": True,
            "reason": f"状态不是 failed：{status}",
        }
    session_id = str(run.get("session_id") or "")
    if not session_id or session_store.get_session(session_id) is None:
        return {"run_id": run_id, "skipped": True, "reason": "会话不存在"}
    try:
        response = supervisor.answer(
            str(run.get("question") or ""),
            session_id=session_id,
            user_id=str(user_id),
            idempotency_key=f"replay:{run_id}",
        )
    except Exception as exc:
        return {
            "run_id": run_id,
            "session_id": session_id,
            "skipped": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "run_id": run_id,
        "session_id": session_id,
        "skipped": False,
        "status": str(response.get("termination_reason") or "completed"),
        "answer_length": len(str(response.get("answer") or "")),
    }


__all__ = ["list_failed_runs", "replay_failed_run"]
