"""相似个例匹配 Agent 端到端测试：覆盖各种自然语言问法。

每类问法断言：
- 响应协议字段齐全且不含 audit；
- matched_cases 固定最多 3 个、按 retrieval_score 降序；
- 最高相似个例的灾种/区域符合问法预期。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from app.agents.smart_case_match.schemas import SmartCaseMatchRequest, SmartCaseMatchResponse
from app.agents.smart_case_match.workflow import progress

from .fakes import build_agent_with_fakes, default_chat_handlers
from .fixtures import build_cases, build_chunks, build_images


def _agent(**kwargs):
    """构造带默认假 LLM 响应的 Agent。"""
    return build_agent_with_fakes(
        build_cases(),
        build_chunks(),
        build_images(),
        chat_handlers=default_chat_handlers(build_cases()),
        **kwargs,
    )


def _request(**fields) -> SmartCaseMatchRequest:
    """构造匹配请求。"""
    return SmartCaseMatchRequest(**fields)


def _assert_response_ok(self: unittest.TestCase, response, expected_family: tuple[str, ...]) -> None:
    """通用断言：协议字段、top3、降序、无 audit、灾种符合预期。"""
    data = response.model_dump()
    for key in ("run_id", "status", "query_summary", "matched_cases", "forecast_summary", "forecast_tips", "warnings"):
        self.assertIn(key, data)
    self.assertNotIn("audit", data)
    self.assertIn(response.status, ("completed", "degraded", "failed"))
    self.assertLessEqual(len(response.matched_cases), 3)
    scores = [item["retrieval_score"] for item in response.matched_cases]
    self.assertEqual(scores, sorted(scores, reverse=True))
    if response.matched_cases:
        top = response.matched_cases[0]
        self.assertTrue(
            any(disaster in top["disaster_types"] for disaster in expected_family),
            msg=f"top case {top['case_id']} disasters={top['disaster_types']}",
        )


class TestAgentPhrasings(unittest.TestCase):
    """各种自然语言问法 → 匹配结果。"""

    def test_rainstorm_jinnan_phrasing(self) -> None:
        """暴雨+晋南问法：像历史上哪几次。"""
        resp = _agent().run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋南"],
            raw_query="晋南这次暴雨过程像历史上哪几次？",
        ))
        _assert_response_ok(self, resp, ("暴雨", "大暴雨", "强降水", "短时强降水"))
        top = resp.matched_cases[0]["case_id"]
        self.assertIn(top, {"c01", "c17"})

    def test_short_duration_heavy_rain_phrasing(self) -> None:
        """短时强降水问法：有没有类似过程可参考。"""
        resp = _agent().run(_request(
            disaster_types=["短时强降水"],
            affected_areas=["晋南"],
            raw_query="有没有类似这样的短时强降水过程可以参考？",
        ))
        _assert_response_ok(self, resp, ("短时强降水", "强降水", "暴雨"))
        self.assertTrue(any(
            "短时强降水" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_severe_convection_phrasing(self) -> None:
        """强对流问法：找相似个例参考分析。"""
        resp = _agent().run(_request(
            disaster_types=["强对流"],
            raw_query="近期强对流过程请找相似个例参考分析。",
        ))
        _assert_response_ok(self, resp, ("强对流", "雷暴大风", "冰雹"))
        self.assertTrue(any(
            "强对流" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_thunderstorm_gale_phrasing(self) -> None:
        """雷暴大风问法：参考历史上的做法。"""
        resp = _agent().run(_request(
            disaster_types=["雷暴大风"],
            affected_areas=["晋北"],
            raw_query="这次雷暴大风过程参考一下历史上的做法。",
        ))
        _assert_response_ok(self, resp, ("雷暴大风", "大风", "强对流"))
        self.assertTrue(any(
            "雷暴大风" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_cold_wave_january_phrasing(self) -> None:
        """寒潮+1月问法：有没有相似的历史个例。"""
        resp = _agent().run(_request(
            disaster_types=["寒潮"],
            date="2025年1月",
            raw_query="1月的寒潮过程有没有相似的历史个例？",
        ))
        _assert_response_ok(self, resp, ("寒潮", "低温", "雨雪"))
        self.assertTrue(any(
            "寒潮" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_gale_province_phrasing(self) -> None:
        """大风+全省问法：怎么做预报。"""
        resp = _agent().run(_request(
            disaster_types=["大风"],
            affected_areas=["全省"],
            raw_query="全省大风天气，怎么做预报？参考相似个例。",
        ))
        _assert_response_ok(self, resp, ("大风", "雷暴大风"))
        self.assertIn(resp.matched_cases[0]["case_id"], {"c12", "c04"})

    def test_snowfall_phrasing(self) -> None:
        """降雪问法：找历史相似案例。"""
        resp = _agent().run(_request(
            disaster_types=["降雪"],
            affected_areas=["山西中部"],
            raw_query="这次降雪过程找历史相似案例。",
        ))
        _assert_response_ok(self, resp, ("降雪", "暴雪", "雨雪"))
        self.assertTrue(any(
            "降雪" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_heavy_snow_phrasing(self) -> None:
        """暴雪问法：像不像历史哪几次。"""
        resp = _agent().run(_request(
            disaster_types=["暴雪"],
            affected_areas=["山西中部"],
            raw_query="这次暴雪过程像不像历史哪几次？",
        ))
        _assert_response_ok(self, resp, ("暴雪", "降雪"))
        self.assertIn(resp.matched_cases[0]["case_id"], {"c15", "c06"})
    def test_high_temperature_july_phrasing(self) -> None:
        """高温+7月问法：参考历史个例做预报。"""
        resp = _agent().run(_request(
            disaster_types=["高温"],
            date="2025年7月",
            raw_query="7月高温过程参考历史个例怎么做预报？",
        ))
        _assert_response_ok(self, resp, ("高温",))
        self.assertIn(resp.matched_cases[0]["case_id"], {"c07", "c20"})

    def test_sand_dust_phrasing(self) -> None:
        """沙尘问法：有没有类似的历史过程。"""
        resp = _agent().run(_request(
            disaster_types=["沙尘"],
            affected_areas=["晋北"],
            raw_query="沙尘天气有没有类似的历史过程？",
        ))
        _assert_response_ok(self, resp, ("沙尘", "大风"))
        self.assertTrue(any(
            "沙尘" in item["disaster_types"] or "沙尘" in item["disaster_types"]
            for item in resp.matched_cases
        ))

    def test_fog_phrasing(self) -> None:
        """雾问法：参考相似个例分析。"""
        resp = _agent().run(_request(
            disaster_types=["雾"],
            affected_areas=["晋南"],
            raw_query="雾天气参考相似个例分析一下。",
        ))
        _assert_response_ok(self, resp, ("雾", "霜冻"))
        self.assertTrue(any(
            "雾" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_frost_phrasing(self) -> None:
        """霜冻问法：找相似个例。"""
        resp = _agent().run(_request(
            disaster_types=["霜冻"],
            affected_areas=["晋北"],
            raw_query="霜冻过程找相似个例。",
        ))
        _assert_response_ok(self, resp, ("霜冻", "低温", "雾"))
        self.assertTrue(any(
            "霜冻" in item["disaster_types"] for item in resp.matched_cases
        ))

    def test_composite_rainstorm_gale_phrasing(self) -> None:
        """复合灾种问法：暴雨伴大风。"""
        resp = _agent().run(_request(
            disaster_types=["暴雨", "大风"],
            raw_query="这次暴雨并伴有大风的复合过程，参考历史相似个例。",
        ))
        _assert_response_ok(self, resp, ("暴雨", "大风", "雷暴大风", "强对流"))
        all_types = [item["disaster_types"] for item in resp.matched_cases]
        flattened = [t for types in all_types for t in types]
        self.assertTrue(any("暴雨" in t for t in flattened))
        self.assertTrue(any("大风" in t for t in flattened))

    def test_follow_up_explain(self) -> None:
        """多轮追问：为什么选第 2 个（基于上次结果解释，不重跑管线）。"""
        agent = _agent()
        first = agent.run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋南"],
            raw_query="晋南暴雨过程像历史上哪几次？",
        ))
        self.assertTrue(first.matched_cases)
        follow = agent.run(_request(
            previous_results=first.model_dump(),
            follow_up="为什么选第 2 个？",
        ))
        self.assertNotEqual(follow.run_id, first.run_id)
        self.assertEqual(len(follow.matched_cases), len(first.matched_cases))
        second = follow.matched_cases[1]
        self.assertIn("explanation", second)
        self.assertIn("follow_up", second)
        self.assertIn("为什么选第 2 个", second["follow_up"])

    def test_follow_up_with_new_conditions_reruns(self) -> None:
        """追问携带新区域条件时重跑全管线（结果随条件变化）。"""
        agent = _agent()
        first = agent.run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋南"],
            raw_query="晋南暴雨过程像历史上哪几次？",
        ))
        second = agent.run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋北"],
            raw_query="换到晋北再匹配一次暴雨。",
            previous_results=first.model_dump(),
            follow_up="换到晋北再试一次",
        ))
        self.assertNotEqual(first.matched_cases[0]["case_id"], second.matched_cases[0]["case_id"])
        self.assertTrue(any(
            area in ("大同", "朔州") for area in second.matched_cases[0]["affected_areas"]
        ))

    def test_llm_unavailable_degrades_with_rule_fallback(self) -> None:
        """LLM 不可用时整条管线降级：规则参考 + 保守摘要 + 警告。"""
        resp = _agent(chat_available=False).run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋南"],
            raw_query="晋南暴雨参考历史相似个例。",
        ))
        _assert_response_ok(self, resp, ("暴雨", "大暴雨", "强降水", "短时强降水"))
        self.assertTrue(resp.matched_cases)
        self.assertTrue(any("降级" in item or "规则" in item for item in resp.warnings))

    def test_embedding_unavailable_degrades(self) -> None:
        """Embedding 不可用时退化为纯结构化排序并给出警告。"""
        resp = _agent(embedding_available=False).run(_request(
            disaster_types=["暴雨"],
            affected_areas=["晋南"],
            raw_query="晋南暴雨参考历史相似个例。",
        ))
        _assert_response_ok(self, resp, ("暴雨", "大暴雨", "强降水", "短时强降水"))
        self.assertTrue(any("语义补充不可用" in item for item in resp.warnings))

    def test_invalid_request_rejected(self) -> None:
        """请求没有可用业务条件时被协议校验拒绝。"""
        with self.assertRaises(ValueError):
            _request(raw_query="   ")

    def test_agent_health(self) -> None:
        """health 报告数据源与模型状态。"""
        agent = _agent()
        health = agent.health()
        self.assertEqual(health["pg_case_count"], 20)
        self.assertTrue(health["rerank_available"])
        self.assertTrue(health["chat_available"])


if __name__ == "__main__":
    unittest.main()

class _FakeRedis:
    """内存版缓存客户端：记录 get/set 调用，支持预置缓存值。"""

    def __init__(self, preset: dict | None = None):
        self.store: dict[str, dict] = dict(preset or {})
        self.get_calls: list[str] = []
        self.set_calls: list[tuple[str, dict, int | None]] = []

    def get_json(self, key: str):
        self.get_calls.append(key)
        return self.store.get(key)

    def set_json(self, key: str, value, ttl_seconds: int | None = None):
        self.set_calls.append((key, value, ttl_seconds))
        self.store[key] = value
        return True


class TestResultCache(unittest.TestCase):
    """结果缓存：命中跳过全管线、写缓存只对 completed 非空结果、剥离过期图片 URL。"""

    def test_cache_key_differs_when_semantic_differs(self) -> None:
        """同一结构化条件、不同描述 → 不同缓存键，避免错误命中。"""
        agent = _agent()
        request_a = _request(
            disaster_types=["暴雨"], affected_areas=["晋南"], raw_query="晋南暴雨过程像哪次？"
        )
        request_b = _request(
            disaster_types=["暴雨"], affected_areas=["晋南"], raw_query="晋南这次过程持续多久？"
        )
        self.assertNotEqual(agent._cache_key(request_a), agent._cache_key(request_b))
        # 相同描述 → 相同缓存键（可命中）。
        self.assertEqual(agent._cache_key(request_a), agent._cache_key(request_a))

    def test_cache_hit_skips_graph_and_strips_image_urls(self) -> None:
        """命中缓存：不再跑图，matched_cases 的预签名 URL 被剥离并追加提示。"""
        cached_dump = {
            "run_id": "cached-run",
            "status": "completed",
            "query_summary": {"process_name": "晋南暴雨"},
            "matched_cases": [{
                "case_id": "c01",
                "rank": 1,
                "title": "历史个例",
                "date_range": "2025-07",
                "disaster_types": ["暴雨"],
                "affected_areas": ["晋南"],
                "retrieval_score": 0.9,
                "evidence_images": [{"image_id": "img-1", "url": "http://presigned/expired"}],
                "supplemental_images": [{"image_id": "img-2", "url": "http://presigned/expired"}],
            }],
            "forecast_summary": {"similarity_assessment": "相似"},
            "forecast_tips": [],
            "warnings": [],
        }
        fake = _FakeRedis(preset={"smart_case_match:v1:test": cached_dump})
        agent = _agent(redis_client=fake)
        # 预置同一个 key，确保命中（key 本身由内部逻辑生成，这里直接写入假 store）。
        key = agent._cache_key(_request(
            disaster_types=["暴雨"], affected_areas=["晋南"], raw_query="晋南暴雨过程像哪次？"
        ))
        fake.store[key] = cached_dump
        resp = agent.run(_request(
            disaster_types=["暴雨"], affected_areas=["晋南"], raw_query="晋南暴雨过程像哪次？"
        ))
        self.assertEqual(resp.run_id, "cached-run")
        self.assertIn("缓存结果", "".join(resp.warnings))
        # 图未被调用：matched_cases 里的图片 URL 已剥离。
        images = resp.matched_cases[0]["evidence_images"]
        self.assertEqual(images[0]["url"], "")
        self.assertEqual(resp.matched_cases[0]["supplemental_images"][0]["url"], "")

    def test_cache_write_only_for_completed_non_empty(self) -> None:
        """降级/空结果不写缓存，避免缓存失败响应。"""
        fake = _FakeRedis()
        agent = _agent(redis_client=fake)
        # 直接构造降级响应调用 _set_cached。
        degraded = SmartCaseMatchResponse(
            run_id="r", status="degraded", query_summary={}, matched_cases=[], warnings=[]
        )
        agent._set_cached("k", degraded)
        self.assertEqual(fake.set_calls, [])
        # completed 且非空 → 写入。
        completed = SmartCaseMatchResponse(
            run_id="r", status="completed", query_summary={},
            matched_cases=[{"case_id": "c01"}], warnings=[],
        )
        agent._set_cached("k2", completed)
        self.assertEqual(len(fake.set_calls), 1)
        self.assertEqual(fake.set_calls[0][0], "k2")
        self.assertEqual(fake.set_calls[0][2], 21600)

    def test_run_writes_cache_after_full_pipeline(self) -> None:
        """全量跑通后写入缓存，供下次命中。"""
        fake = _FakeRedis()
        agent = _agent(redis_client=fake)
        resp = agent.run(_request(
            disaster_types=["暴雨"], affected_areas=["晋南"], raw_query="晋南暴雨过程像历史上哪几次？"
        ))
        self.assertEqual(resp.status, "completed")
        self.assertTrue(fake.set_calls)
        key, value, _ = fake.set_calls[0]
        self.assertTrue(key.startswith("smart_case_match:v1:"))
        self.assertTrue(value["matched_cases"])

    def test_run_forwards_progress_snapshots_and_cleans_listener(self) -> None:
        """on_progress 应收到节点级进度快照，且任务结束后监听被移除。"""
        received: list[dict] = []

        def on_progress(snapshot: dict) -> None:
            received.append(snapshot)

        resp = _agent().run(
            _request(
                disaster_types=["暴雨"],
                affected_areas=["晋南"],
                raw_query="晋南暴雨过程像历史上哪几次？",
            ),
            on_progress=on_progress,
        )
        self.assertEqual(resp.status, "completed")
        # 8 节点图会多次调用 progress.update，至少应收到早期与逐例提炼阶段。
        messages = [item["message"] for item in received]
        self.assertTrue(any("输入已标准化" in m for m in messages), msg=messages)
        self.assertTrue(any("正在提炼第 1/3 个相似个例" in m for m in messages), msg=messages)
        self.assertTrue(any("正在提炼第 2/3 个相似个例" in m for m in messages), msg=messages)
        # 快照应携带百分比，且单调不倒退。
        percentages = [item["percentage"] for item in received]
        self.assertEqual(percentages, sorted(percentages))
        # 运行结束后监听必须移除：对同一 run_id 再 update，回调不应再触发。
        before = len(received)
        progress.update(resp.run_id, "after", "运行结束后的残留更新", 100)
        self.assertEqual(len(received), before)

