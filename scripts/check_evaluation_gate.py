"""评测门禁检查：读取评测报告 JSON，对照阈值输出是否达标。

用法：
    python scripts/check_evaluation_gate.py --report .tmp/eval-report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 仓库根用于解析 backend 包，backend 目录用于解析 app 包，两者都需要。
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend.evals.runners.harness import GATE_THRESHOLDS  # noqa: E402


def check_report(path: Path) -> int:
    """读取报告并逐项对照门禁阈值。

    参数说明：
        path: 评测报告 JSON 路径。
    返回：
        0 表示全部达标；1 表示存在不达标指标；2 表示报告缺失/结构异常。
    """
    if not path.is_file():
        print(f"评测报告不存在：{path}")
        return 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    summary = payload.get("summary") or {}
    ok = True
    print(f"报告：{path}（数据集 {payload.get('dataset_version')}，模式 {'真实' if payload.get('real_model') else '离线'}）")
    for metric, threshold in GATE_THRESHOLDS.items():
        actual = summary.get(metric)
        if actual is None:
            continue
        if (
            metric == "evidence_id_hit_rate"
            and summary.get("evidence_id_scoped_count", 0.0) <= 0
        ):
            print("  [跳过] evidence_id_hit_rate：运行期响应未暴露 chunk_id")
            continue
        passed = float(actual) >= float(threshold)
        ok = ok and passed
        # Windows GBK 控制台无法输出 emoji，使用中文标记。
        print(f"  {'[通过]' if passed else '[未达标]'} {metric}: {actual} >= {threshold}")
    return 0 if ok else 1


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="黄金评测门禁检查")
    parser.add_argument("--report", type=Path, default=Path(".tmp/eval-report.json"))
    args = parser.parse_args()
    return check_report(args.report)


if __name__ == "__main__":
    raise SystemExit(main())
