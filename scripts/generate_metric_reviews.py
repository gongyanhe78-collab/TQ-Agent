"""为已入库个例生成指标人工复核清单。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.metric_review import generate_metric_reviews
from app.builder.persisted_cases import load_persisted_cases
from app.core.config import Settings


def main() -> int:
    """加载持久化个例并生成 pending 复核记录。"""
    settings = Settings.from_env()
    cases = load_persisted_cases(settings)
    count = sum(generate_metric_reviews(settings, case) for case in cases)
    print(json.dumps({"cases": len(cases), "reviews": count}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
