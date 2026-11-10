"""为已入库个例补建 case_embedding 向量。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.case_embedding import build_case_embeddings
from app.builder.persisted_cases import load_persisted_cases
from app.core.config import Settings
from app.storage.milvus.cases import delete_stale_case_vectors


def main() -> int:
    """加载持久化个例并重建个例级向量。"""
    settings = Settings.from_env()
    cases = load_persisted_cases(settings)
    stale = delete_stale_case_vectors(
        settings,
        [str(case.case.case_id) for case in cases],
    )
    result = build_case_embeddings(settings, cases)
    print(json.dumps({**result, "stale_deleted": stale}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
