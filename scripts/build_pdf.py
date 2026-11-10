"""构建单个 PDF 的命令行入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.builder.pipeline import build_pdf
from app.core.config import Settings


def main() -> int:
    """解析参数并执行单 PDF 构建。"""
    parser = argparse.ArgumentParser(description="构建单个 PDF 到 PostgreSQL 与 Milvus")
    parser.add_argument("pdf", help="PDF 文件路径")
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="仅使用规则指标，不调用 LLM",
    )
    args = parser.parse_args()
    result = build_pdf(
        Path(args.pdf),
        Settings.from_env(),
        use_llm_metrics=not args.skip_llm,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
