"""对比评测报告与基线：输出指标变化表，门禁指标回退超阈值返回非零。

用法：
    python scripts/compare_evaluation_baseline.py --report .tmp/eval-stage1.json \
        --baseline docs/evals/baseline-20261214.json --threshold 0.02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 仓库根与 backend 目录都加入 sys.path（与其它 scripts 一致）。
sys.path.insert(0, str(PROJECT_ROOT / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend.evals.runners.harness import GATE_THRESHOLDS

DEFAULT_BASELINE = Path(__file__).resolve().parents[1] / "docs" / "evals" / "baseline-20261214.json"


def load_summary(path: Path) -> dict[str, float]:
    """读取评测报告 summary；缺失时返回空字典。"""
    if not path.is_file():
        print(f"报告不存在：{path}")
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(v) for k, v in (payload.get("summary") or {}).items() if isinstance(v, (int, float))}


def compare(report: Path, baseline: Path, threshold: float) -> int:
    """对比两个报告的门禁指标并返回是否回退。

    参数说明：
        report: 本次评测报告 JSON 路径。
        baseline: 基线评测报告 JSON 路径。
        threshold: 允许的最大下降幅度（0~1 小数，如 0.02 表示 2 个百分点）。
    返回：
        0 表示无回退；1 表示存在回退或低于门禁；2 表示报告缺失。
    """
    current = load_summary(report)
    base = load_summary(baseline)
    if not current:
        return 2
    if not base:
        print("警告：基线为空，跳过对比（仅检查门禁）。")
        base = {}

    ok = True
    print("指标对比（本次 vs 基线）：")
    for metric, gate in GATE_THRESHOLDS.items():
        cur = current.get(metric)
        old = base.get(metric)
        if cur is None:
            continue
        # 无基线时只做门禁检查。
        if old is None:
            passed = cur >= gate
            ok = ok and passed
            print(f"  {'[通过]' if passed else '[未达标]'} {metric}: {cur} >= {gate}（无基线）")
            continue
        delta = cur - old
        regressed = cur < gate or delta < -threshold
        ok = ok and not regressed
        flag = "[通过]" if not regressed else "[回退]"
        print(f"  {flag} {metric}: {old} -> {cur}（Δ{delta:+.4f}，阈值 {gate}，容差 {threshold}）")
    # Ragas 客观指标：信息性对比（不进硬门禁，避免 LLM-as-Judge 抖动误报）。
    ragas_keys = sorted(
        key for key in current
        if key.startswith("ragas_") and key != "ragas_sample_count"
    )
    if ragas_keys:
        print("Ragas 客观指标（信息性，不进门禁）：")
        for key in ragas_keys:
            cur = current.get(key)
            old = base.get(key)
            if old is None:
                print(f"  {key}: {cur}（无基线）")
                continue
            delta = cur - old
            print(f"  {key}: {old} -> {cur}（Δ{delta:+.4f}）")
    return 0 if ok else 1


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="评测报告 vs 基线对比")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        print("threshold 需在 0~1 之间")
        return 2
    return compare(args.report, args.baseline, args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
