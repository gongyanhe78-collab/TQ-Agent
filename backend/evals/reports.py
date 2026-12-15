"""评测报告：JSON 与 Markdown 从同一 EvaluationReport 对象生成。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas.dataset import EvaluationReport


def report_to_dict(report: EvaluationReport) -> dict[str, Any]:
    """把报告对象转换为可序列化字典（含失败样例明细）。"""
    return {
        "git_commit": report.git_commit,
        "dataset_sha256": report.dataset_sha256,
        "dataset_version": report.dataset_version,
        "started_at": report.started_at,
        "ended_at": report.ended_at,
        "real_model": report.real_model,
        "summary": report.summary,
        "results": [item.model_dump() for item in report.results],
        "failures": [item.model_dump() for item in report.failures],
    }


def write_json(report: EvaluationReport, path: Path) -> None:
    """写出机器可读的 JSON 报告。

    参数说明：
        report: 评测报告对象。
        path: 输出文件路径（父目录自动创建）。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report_to_dict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_markdown(report: EvaluationReport, path: Path) -> None:
    """从同一报告对象写出 Markdown 报告（不与 JSON 各自计算指标）。

    参数说明：
        report: 评测报告对象。
        path: 输出文件路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 黄金评测报告",
        "",
        f"- 数据集版本：{report.dataset_version}",
        f"- 数据集哈希：`{report.dataset_sha256}`",
        f"- Git 提交：`{report.git_commit}`",
        f"- 运行模式：{'真实模型' if report.real_model else '离线夹具'}",
        f"- 开始时间：{report.started_at}",
        f"- 结束时间：{report.ended_at}",
        f"- 样例数：{len(report.results)}",
        "",
        "## 汇总指标",
        "",
        "| 指标 | 值 |",
        "| --- | --- |",
    ]
    for key, value in report.summary.items():
        if (
            key == "evidence_id_hit_rate"
            and report.summary.get("evidence_id_scoped_count", 0) <= 0
        ):
            lines.append(f"| {key} | N/A（运行期响应未暴露 chunk_id） |")
        elif key == "evidence_id_scoped_count":
            lines.append(f"| {key} | {value} |")
        else:
            lines.append(f"| {key} | {value} |")
    if report.summary.get("evidence_id_scoped_count", 0) <= 0:
        lines.extend([
            "",
            "> 说明：当前 Supervisor 运行期响应未返回 chunk_id，"
            "`evidence_id_hit_rate` 无可评估样本；chunk 检索质量继续由"
            "`backend/evals/retrieval_golden_100.json` 的离线检索指标评估。",
        ])
    ragas_keys = [
        key for key in report.summary
        if key.startswith("ragas_") and key != "ragas_sample_count"
    ]
    if ragas_keys:
        lines.extend([
            "",
            "## Ragas 客观指标（LLM-as-Judge）",
            "",
            "> 忠实度（faithfulness）：回答忠于检索上下文的程度；回答相关性"
            "（answer_relevancy）：回答切题程度。由 DashScope 兼容端点作为评判模型计算，"
            "供参考，不参与硬门禁。",
            "",
            "| 指标 | 值 |",
            "| --- | --- |",
        ])
        for key in ragas_keys:
            lines.append(f"| {key} | {report.summary.get(key)} |")
        if report.summary.get("ragas_sample_count", 0) > 0:
            lines.append(
                f"| 评估样本数 | {int(report.summary['ragas_sample_count'])} |"
            )
    lines.append("")
    lines.append("## 失败样例")
    lines.append("")
    if not report.failures:
        lines.append("无。")
    else:
        lines.append("| 样例 | 类别 | 期望路由 | 实际路由 | 期望个例 | 实际个例 | 错误 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for item in report.failures:
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} |".format(
                    item.case_id,
                    item.category,
                    item.expected_route,
                    item.actual_route,
                    ",".join(item.expected_case_codes),
                    ",".join(item.actual_case_codes),
                    item.error,
                )
            )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
