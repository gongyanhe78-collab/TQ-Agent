"""黄金评测门禁检查与基线对比工具。

脚本入口保留在 scripts/ 下，核心实现统一收敛到本模块。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .runners.harness import GATE_THRESHOLDS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = PROJECT_ROOT / "docs" / "evals" / "baseline-20261214.json"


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


def check_gate_main() -> int:
    """门禁检查命令行入口。"""
    parser = argparse.ArgumentParser(description="黄金评测门禁检查")
    parser.add_argument("--report", type=Path, default=Path(".tmp/eval-report.json"))
    args = parser.parse_args()
    return check_report(args.report)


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


def compare_baseline_main() -> int:
    """基线对比命令行入口。"""
    parser = argparse.ArgumentParser(description="评测报告 vs 基线对比")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--threshold", type=float, default=0.05)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        print("threshold 需在 0~1 之间")
        return 2
    return compare(args.report, args.baseline, args.threshold)
