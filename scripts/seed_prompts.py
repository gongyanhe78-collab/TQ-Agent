"""把当前代码内置 Prompt 抽取并灌入版本库（阶段7）。

用法：
    python scripts/seed_prompts.py
执行后为 supervisor.main / supervisor.intent_classifier 等写入 version=1，
已存在时不覆盖（幂等）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_FILE = PROJECT_ROOT / "backend" / "app" / "prompts" / "seed_prompts.json"


def main() -> int:
    """执行种子写入；返回 0。"""
    # 脚本需要以 backend 为包根导入应用模块，因此在这里动态加入 sys.path。
    sys.path.insert(0, str(PROJECT_ROOT / "backend"))
    sys.path.insert(0, str(PROJECT_ROOT))

    from app.core.config import Settings
    from app.db.base import create_db_engine
    from app.db.prompt_repository import PromptRepository

    # 主 Supervisor 提示词直接引用代码常量，保证与当前行为一致。
    from app.agents.harness.deep_agents_runtime import _PRODUCTION_SYSTEM_PROMPT

    entries = [
        {
            "name": "supervisor.main",
            "content": _PRODUCTION_SYSTEM_PROMPT,
            "params": {},
        },
    ]
    seed = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    entries.extend(seed.get("entries", []))

    settings = Settings.from_env()
    engine = create_db_engine(settings)
    repo = PromptRepository(engine)
    written = repo.seed_if_missing(entries)
    print(f"已写入 {written} 条 Prompt 种子（已存在的不覆盖）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
