"""重放 failed 状态的 Agent 运行。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.container import build_container  # noqa: E402
from app.services.query.run_replay import list_failed_runs, replay_failed_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """命令行入口：默认 dry-run，显式 execute 才真正重放。"""
    parser = argparse.ArgumentParser(description="重放 failed Agent 运行")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    container = build_container()
    store = container.session_store_for(str(args.user_id))
    if args.run_id:
        candidates = [{"run_id": str(args.run_id)}]
    else:
        candidates = list_failed_runs(store, limit=max(1, int(args.limit)))
    if not candidates:
        print("没有需要重放的失败运行")
        return 0
    for item in candidates:
        run_id = str(item.get("run_id") or "")
        if not args.execute:
            print(f"[dry-run] run_id={run_id}")
            continue
        result = replay_failed_run(
            store,
            container.supervisor,
            run_id,
            user_id=str(args.user_id),
        )
        print(
            f"run_id={run_id} skipped={result.get('skipped')} "
            f"status={result.get('status') or result.get('reason')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
