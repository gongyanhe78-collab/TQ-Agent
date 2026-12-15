"""动态配置灰度服务测试（阶段8）：权重分桶、用户组、条件、开关、缓存失效与请求上下文。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from sqlalchemy import create_engine

from app.core.config import Settings
from app.core.config_ctx import (
    current_model_resolution,
    current_model_resolution_for,
    set_model_resolution,
)
from app.db.base import Base
from app.db.config_repository import ConfigRepository
from app.services.config_service import ConfigService, _stable_hash


class ConfigServiceTestCase(unittest.TestCase):
    """共享 SQLite 内存引擎的灰度服务测试基类。"""

    def setUp(self) -> None:
        """重建内存表并准备启用状态的灰度服务。"""
        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.settings = Settings.from_env()
        self.service = ConfigService(
            ConfigRepository(self.engine),
            settings=self.settings,
            enabled=True,
        )
        set_model_resolution(None)

    def tearDown(self) -> None:
        """释放引擎并清空请求上下文。"""
        self.engine.dispose()
        set_model_resolution(None)

    def _put(self, key: str, rule: dict) -> None:
        """写入配置并失效缓存。"""
        self.service.upsert(key, rule, updated_by="admin")

    def test_static_default_when_disabled(self) -> None:
        """总开关关闭时恒返回静态默认，不查库。"""
        service = ConfigService(
            ConfigRepository(self.engine),
            settings=self.settings,
            enabled=False,
        )
        resolved = service.resolve("dashscope_chat_model", user_id="u1")
        self.assertEqual(resolved["source"], "static")
        self.assertEqual(resolved["value"], self.settings.dashscope_chat_model)

    def test_static_default_without_config(self) -> None:
        """未配置任何动态规则时返回静态默认。"""
        resolved = self.service.resolve("dashscope_chat_model", user_id="u1")
        self.assertEqual(resolved["source"], "static")
        self.assertEqual(resolved["value"], self.settings.dashscope_chat_model)

    def test_weight_zero_always_default(self) -> None:
        """weight=0（一键回退全量旧）时任何用户都走默认值。"""
        self._put("dashscope_chat_model", {
            "default_value": "qwen3.7-flash",
            "variants": [{"value": "qwen3.8-flash", "weight": 0.0}],
        })
        for uid in ["u1", "u2", "u3"]:
            resolved = self.service.resolve("dashscope_chat_model", user_id=uid)
            self.assertEqual(resolved["value"], "qwen3.7-flash")
            self.assertEqual(resolved["source"], "dynamic")

    def test_weight_full_all_variant(self) -> None:
        """weight=1（一键全量切新）时所有用户都走新变体。"""
        self._put("dashscope_chat_model", {
            "default_value": "qwen3.7-flash",
            "variants": [{"value": "qwen3.8-flash", "weight": 1.0}],
        })
        for uid in ["u1", "u2"]:
            resolved = self.service.resolve("dashscope_chat_model", user_id=uid)
            self.assertEqual(resolved["value"], "qwen3.8-flash")
            self.assertEqual(resolved["variant"], "qwen3.8-flash")

    def test_weighted_split_deterministic(self) -> None:
        """10% 权重下：分桶结果确定且约 10% 用户落入新变体。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 0.1}],
        })
        hits = sum(
            1
            for uid in [f"user{i}" for i in range(200)]
            if self.service.resolve("dashscope_chat_model", user_id=uid)["value"] == "new"
        )
        # 确定性：同一用户重复解析结果一致。
        first = self.service.resolve("dashscope_chat_model", user_id="user7")
        second = self.service.resolve("dashscope_chat_model", user_id="user7")
        self.assertEqual(first["value"], second["value"])
        # 比例落在 5%~15% 区间（200 样本，10% 期望）。
        self.assertGreaterEqual(hits, 10)
        self.assertLessEqual(hits, 30)

    def test_user_group_override(self) -> None:
        """命中 user_group 的用户恒走新变体，不受权重影响。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 0.0, "user_group": ["vip1"]}],
        })
        vip = self.service.resolve("dashscope_chat_model", user_id="vip1")
        normal = self.service.resolve("dashscope_chat_model", user_id="u2")
        self.assertEqual(vip["value"], "new")
        self.assertEqual(normal["value"], "old")

    def test_conditions_role_in(self) -> None:
        """conditions.role_in 命中时按角色走新变体。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 0.0, "conditions": {"role_in": ["admin"]}}],
        })
        admin = self.service.resolve("dashscope_chat_model", user_id="a1", role="admin")
        user = self.service.resolve("dashscope_chat_model", user_id="u1", role="user")
        self.assertEqual(admin["value"], "new")
        self.assertEqual(user["value"], "old")

    def test_delete_rollback(self) -> None:
        """删除配置后回退到静态默认。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 1.0}],
        })
        self.assertEqual(
            self.service.resolve("dashscope_chat_model", user_id="u1")["value"], "new"
        )
        self.assertTrue(self.service.delete("dashscope_chat_model"))
        resolved = self.service.resolve("dashscope_chat_model", user_id="u1")
        self.assertEqual(resolved["value"], self.settings.dashscope_chat_model)
        self.assertEqual(resolved["source"], "static")

    def test_cache_invalidated_on_upsert(self) -> None:
        """更新后立即读取到新规则（缓存主动失效）。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 0.0}],
        })
        self.assertEqual(
            self.service.resolve("dashscope_chat_model", user_id="u1")["value"], "old"
        )
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 1.0}],
        })
        self.assertEqual(
            self.service.resolve("dashscope_chat_model", user_id="u1")["value"], "new"
        )

    def test_apply_request_models_sets_context(self) -> None:
        """apply_request_models 把动态解析结果写入请求上下文。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 1.0}],
        })
        resolved = self.service.apply_request_models(user_id="u1")
        self.assertEqual(resolved["value"], "new")
        ctx = current_model_resolution()
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["model"], "new")
        self.assertEqual(ctx["variant"], "new")
        self.assertEqual(ctx["config_version"], 1)

    def test_apply_request_models_static_clears_context(self) -> None:
        """无动态规则时 apply_request_models 清空请求上下文。"""
        self.service.apply_request_models(user_id="u1")
        self.assertIsNone(current_model_resolution())

    def test_validate_rejects_bad_rule(self) -> None:
        """非法规则（权重超界/未知键无默认值）抛 ValueError。"""
        with self.assertRaises(ValueError):
            self.service.upsert("dashscope_chat_model", {
                "default_value": "old",
                "variants": [{"value": "new", "weight": 1.5}],
            })
        with self.assertRaises(ValueError):
            self.service.upsert("unknown.key", {"variants": []})

    def test_stable_hash_deterministic(self) -> None:
        """稳定哈希对同一输入结果一致且在 0~999 内。"""
        self.assertEqual(_stable_hash("k:u"), _stable_hash("k:u"))
        self.assertGreaterEqual(_stable_hash("k:u"), 0)
        self.assertLess(_stable_hash("k:u"), 1000)

    # ---------- P1：主 Agent（supervisor）灰度 ----------

    def test_apply_request_models_supervisor_slot(self) -> None:
        """只配置 supervisor 模型灰度时，supervisor 槽位被写入、chat 槽位为 None。"""
        self._put("dashscope_supervisor_model", {
            "default_value": "sup-old",
            "variants": [{"value": "sup-new", "weight": 1.0}],
        })
        resolved = self.service.apply_request_models(user_id="u1")
        # 返回值兼容旧契约：返回 chat 槽位解析结果（未配置 chat 时为 static）。
        self.assertEqual(resolved["source"], "static")
        sup = current_model_resolution_for("supervisor")
        self.assertIsNotNone(sup)
        self.assertEqual(sup["model"], "sup-new")
        self.assertEqual(sup["variant"], "sup-new")
        self.assertIsNone(current_model_resolution_for("chat"))

    def test_apply_request_models_dual_slots(self) -> None:
        """chat 与 supervisor 同时配置时两个槽位都写入请求上下文。"""
        self._put("dashscope_chat_model", {
            "default_value": "old",
            "variants": [{"value": "new", "weight": 1.0}],
        })
        self._put("dashscope_supervisor_model", {
            "default_value": "sup-old",
            "variants": [{"value": "sup-new", "weight": 1.0}],
        })
        resolved = self.service.apply_request_models(user_id="u1")
        self.assertEqual(resolved["value"], "new")
        chat = current_model_resolution()
        self.assertEqual(chat["model"], "new")
        sup = current_model_resolution_for("supervisor")
        self.assertEqual(sup["model"], "sup-new")


if __name__ == "__main__":
    unittest.main()