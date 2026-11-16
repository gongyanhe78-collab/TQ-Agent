"""黄金数据集加载器与清单校验测试。"""

from __future__ import annotations

import unittest
from pathlib import Path

from evals.loader import (
    check_reference_integrity,
    load_dataset,
    load_manifest,
    verify_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # backend 目录
DATASET = PROJECT_ROOT / "evals" / "datasets" / "golden_v1.json"
MANIFEST = PROJECT_ROOT / "evals" / "datasets" / "golden_v1_manifest.json"


class TestGoldenDataset(unittest.TestCase):
    """黄金集应能加载、清单哈希一致、引用完整。"""

    def test_load_dataset_and_manifest(self) -> None:
        """数据集与清单应可解析，且样例数非空。"""
        dataset = load_dataset(DATASET)
        manifest = load_manifest(MANIFEST)
        self.assertGreater(len(dataset.cases), 0)
        self.assertEqual(dataset.dataset_version, manifest.dataset_version)

    def test_manifest_hash_consistent(self) -> None:
        """清单哈希应与数据集实际哈希一致（不一致则拒绝运行）。"""
        dataset = load_dataset(DATASET)
        manifest = load_manifest(MANIFEST)
        self.assertEqual([], verify_manifest(dataset, manifest))

    def test_reference_integrity_all_known(self) -> None:
        """期望个例编码应全部存在于权威数据集合中。"""
        dataset = load_dataset(DATASET)
        known = {
            "2025-01-01", "2025-01-02", "2025-01-03", "2025-02-01", "2025-02-02",
            "2025-03-01", "2025-03-02", "2025-03-03", "2025-04-01", "2025-04-02",
            "2025-04-03", "2025-05-01", "2025-05-02", "2025-05-03", "2025-05-04",
            "2025-05-05", "2025-06-01", "2025-06-02", "2025-07-01", "2025-07-02",
            "2025-07-03", "2025-07-04", "2025-07-05", "2025-07-06",
        }
        problems = check_reference_integrity(dataset, known_case_codes=known)
        self.assertEqual([], problems)

    def test_reference_integrity_reports_unknown(self) -> None:
        """缺失引用应被如实上报。"""
        dataset = load_dataset(DATASET)
        problems = check_reference_integrity(dataset, known_case_codes={"2025-01-01"})
        self.assertGreater(len(problems), 0)
        self.assertTrue(any("不在权威数据中" in item for item in problems))


if __name__ == "__main__":
    unittest.main()
