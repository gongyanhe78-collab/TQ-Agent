"""T08 模型定价与费用估算测试。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.services.cost.pricing import estimate_cost, load_pricing, price_for


class PricingTest(unittest.TestCase):
    """价格配置加载、命中与费用估算。"""

    def test_load_pricing_returns_models_and_defaults(self) -> None:
        """内置价格文件应包含 models 与 defaults。"""
        data = load_pricing()
        self.assertIn("models", data)
        self.assertIn("defaults", data)
        self.assertIn("qwen-plus", data["models"])

    def test_price_for_exact_match(self) -> None:
        """精确模型名应命中价格。"""
        price = price_for("qwen-plus", "chat")
        self.assertIsNotNone(price)
        self.assertEqual(price["input_price_per_million"], 0.8)
        self.assertEqual(price["output_price_per_million"], 2.0)

    def test_price_for_contains_match(self) -> None:
        """带版本后缀的模型名应命中基础价格。"""
        price = price_for("qwen-plus-latest", "chat")
        self.assertIsNotNone(price)

    def test_price_for_unknown_returns_none(self) -> None:
        """未知模型应返回 None（由默认价兜底）。"""
        self.assertIsNone(price_for("no-such-model-xyz", "chat"))

    def test_estimate_cost_known_model(self) -> None:
        """已知模型费用应按单价计算（1M token 对应单价）。"""
        cost = estimate_cost("qwen-plus", "chat", 1_000_000, 0)
        self.assertAlmostEqual(cost, 0.8, places=4)

    def test_estimate_cost_unknown_model_uses_kind_default(self) -> None:
        """未知模型应按 chat 默认价估算。"""
        cost = estimate_cost("some-model", "chat", 1_000_000, 1_000_000)
        self.assertAlmostEqual(cost, 2.8, places=4)

    def test_estimate_cost_embedding(self) -> None:
        """Embedding 调用只有输入费用。"""
        cost = estimate_cost("text-embedding-v4", "embedding", 1_000_000, 100)
        self.assertAlmostEqual(cost, 0.7, places=4)


if __name__ == "__main__":
    unittest.main()
