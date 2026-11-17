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
REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
DATASET = REPOSITORY_ROOT / "DEV-DOC" / "eval_data" / "golden_v1.json"
MANIFEST = REPOSITORY_ROOT / "DEV-DOC" / "eval_data" / "golden_v1_manifest.json"
EXPECTED_DISTRIBUTION = {
    "路由": 6,
    "检索": 12,
    "统计": 8,
    "RAG": 10,
    "相似": 8,
    "多轮": 10,
    "故障": 6,
}


class TestGoldenDataset(unittest.TestCase):
    """黄金集应能加载、清单哈希一致、引用完整。"""

    def test_load_dataset_and_manifest(self) -> None:
        """数据集与清单应可解析，且样例数非空。"""
        dataset = load_dataset(DATASET)
        manifest = load_manifest(MANIFEST)
        self.assertEqual(len(dataset.cases), 60)
        self.assertEqual(dataset.dataset_version, manifest.dataset_version)

    def test_category_distribution_matches_gate_dataset(self) -> None:
        """黄金集应按设计形成 6/12/8/10/8/10/6 的七类分布。"""
        dataset = load_dataset(DATASET)
        actual = {
            category: sum(1 for case in dataset.cases if case.category == category)
            for category in EXPECTED_DISTRIBUTION
        }
        self.assertEqual(actual, EXPECTED_DISTRIBUTION)

    def test_retrieval_and_rag_cases_have_chunk_references(self) -> None:
        """检索与 RAG 样例必须引用真实 chunk，才能验证 hit@k/recall。"""
        dataset = load_dataset(DATASET)
        missing = [
            case.case_id
            for case in dataset.cases
            if case.category in {"检索", "RAG"} and not case.expected_chunk_ids
        ]
        self.assertEqual(missing, [])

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

    def test_reference_integrity_reports_unknown_chunk(self) -> None:
        """未知 chunk_id 必须被引用完整性检查发现。"""
        dataset = load_dataset(DATASET)
        problems = check_reference_integrity(
            dataset,
            known_chunk_ids={"7191146c-9c21-43f3-b9f6-7c8035b55418"},
        )
        self.assertGreater(len(problems), 0)
        self.assertTrue(any("原文块" in item for item in problems))


if __name__ == "__main__":
    unittest.main()
