"""黄金数据集加载器：解析数据集、核对清单哈希、执行引用完整性检查。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas.dataset import GoldenDataset, GoldenManifest


def load_dataset(path: Path) -> GoldenDataset:
    """读取 UTF-8 编码的数据集 JSON 并校验结构。

    参数说明：
        path: 数据集文件路径（如 backend/evals/datasets/golden_v1.json）。
    返回：
        解析后的 GoldenDataset；结构不合法时抛 Pydantic 校验异常。
    """
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return GoldenDataset.model_validate(payload)


def load_manifest(path: Path) -> GoldenManifest:
    """读取数据集清单文件。

    参数说明：
        path: 清单文件路径（如 backend/evals/datasets/golden_v1_manifest.json）。
    返回：
        解析后的 GoldenManifest。
    """
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return GoldenManifest.model_validate(payload)


def verify_manifest(dataset: GoldenDataset, manifest: GoldenManifest) -> list[str]:
    """校验数据集哈希与清单一致性。

    参数说明：
        dataset: 已加载的数据集。
        manifest: 已加载的清单。
    返回：
        不一致问题列表；为空表示通过。
    """
    problems: list[str] = []
    if dataset.dataset_version != manifest.dataset_version:
        problems.append(
            f"数据集版本不一致：{dataset.dataset_version} != {manifest.dataset_version}"
        )
    actual_sha = dataset.dataset_sha256()
    if actual_sha != manifest.dataset_sha256:
        problems.append(f"数据集哈希不一致：{actual_sha} != {manifest.dataset_sha256}")
    return problems


def check_reference_integrity(
    dataset: GoldenDataset,
    known_case_codes: set[str] | None = None,
    known_chunk_ids: set[str] | None = None,
) -> list[str]:
    """检查样例期望值是否存在于当前权威数据。

    参数说明：
        dataset: 已加载的数据集。
        known_case_codes: 当前 PG 中存在的个例编码集合；为 None 时跳过个例检查。
        known_chunk_ids: 当前向量库中存在的原文块 ID 集合；为 None 时跳过块检查。
    返回：
        缺失引用问题列表；为空表示通过。
    """
    problems: list[str] = []
    if known_case_codes is not None:
        for case in dataset.cases:
            for code in case.expected_case_codes:
                if code not in known_case_codes:
                    problems.append(f"{case.case_id}: 个例编码 {code} 不在权威数据中")
    if known_chunk_ids is not None:
        for case in dataset.cases:
            for chunk_id in case.expected_chunk_ids:
                if chunk_id not in known_chunk_ids:
                    problems.append(f"{case.case_id}: 原文块 {chunk_id} 不在向量库中")
    return problems
