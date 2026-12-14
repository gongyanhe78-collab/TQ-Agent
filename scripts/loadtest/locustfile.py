"""Locust 压测脚本：登录 → 建会话 → 发问（SSE 流式）→ 记录首字延迟（阶段11）。

由 run_loadtest.ps1 / run_loadtest.sh 调用：
    locust -f scripts/loadtest/locustfile.py --host http://api:8000 --headless \
        -u <users> -r <concurrency> -t <seconds>s --csv .tmp/loadtest/result ...
"""

from __future__ import annotations

import itertools
import json
import os
import random
import time

from locust import HttpUser, between, events, task

# 压测问题池：覆盖结构化检索/计数/开放域，尽量贴近真实使用。
QUESTIONS = [
    "2023年山西有哪些暴雨天气个例？",
    "2025年7月山西发生了几次暴雨？",
    "山西省近三年有哪些高温天气个例？",
    "太原市2024年有没有暴雨过程？",
    "山西2025年6月的降水情况如何？",
]

_PASSWORD = "Test@12345"
# 每个虚拟用户一个独立账号，避免阶段5限流（30次/分钟/用户）污染压测结果。
_USER_COUNT = max(1, int(os.getenv("LOADTEST_USER_COUNT", "20")))
_USER_COUNTER = itertools.count(1)


def _next_user() -> str:
    """按序号取压测账号（loadtest_01..loadtest_N）。"""
    idx = (next(_USER_COUNTER) - 1) % _USER_COUNT
    return f"loadtest_{idx + 1:02d}"


class AgentLoadUser(HttpUser):
    """模拟问答用户：登录 + 建会话 + 流式发问。"""

    wait_time = between(3, 6)
    token: str = ""
    session_id: str = ""

    def on_start(self) -> None:
        """登录并创建会话。"""
        self.token = self._ensure_user()
        self.session_id = self._create_session()

    def _ensure_user(self) -> str:
        """登录；账号不存在时先注册再登录，返回 access_token。"""
        username = _next_user()
        body = json.dumps({"username": username, "password": _PASSWORD})
        headers = {"Content-Type": "application/json"}
        resp = self.client.post("/api/auth/login", data=body, headers=headers, name="login")
        if resp.status_code == 200:
            return resp.json()["access_token"]
        reg = self.client.post("/api/auth/register", data=body, headers=headers, name="register")
        if reg.status_code in (200, 201):
            return reg.json()["access_token"]
        login = self.client.post("/api/auth/login", data=body, headers=headers, name="login")
        if login.status_code == 200:
            return login.json()["access_token"]
        raise RuntimeError(f"无法登录/注册 {username}: {resp.status_code}")

    def _create_session(self) -> str:
        """创建空会话，返回 session_id。"""
        resp = self.client.post(
            "/api/sessions",
            json={"title": "压测会话"},
            headers={"Authorization": f"Bearer {self.token}"},
            name="create_session",
        )
        if resp.status_code in (200, 201):
            data = resp.json()
            return str(data.get("session_id") or "")
        return ""

    @task(5)
    def ask_stream(self) -> None:
        """SSE 流式发问：记录首 token（第一个 delta）与完整回答延迟（自定义事件）。"""
        question = random.choice(QUESTIONS)
        headers = {"Authorization": f"Bearer {self.token}"}
        payload = {"question": question, "session_id": self.session_id}
        start = time.perf_counter()
        first_byte_sec: float | None = None
        first_delta_sec: float | None = None
        chunks = 0
        status_code = 0
        try:
            with self.client.post(
                "/api/query/stream",
                json=payload,
                headers=headers,
                name="query_stream",
                catch_response=True,
                stream=True,
                timeout=120,
            ) as resp:
                status_code = resp.status_code
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if first_byte_sec is None:
                        first_byte_sec = time.perf_counter() - start
                    # 首个业务 token：SSE delta 事件（data 里带 "type":"delta"）。
                    if first_delta_sec is None and '"type":"delta"' in line:
                        first_delta_sec = time.perf_counter() - start
                    chunks += 1
                total = time.perf_counter() - start
                # 非 2xx（401/422/500 等）一律按失败计，避免掩盖真实错误。
                if 200 <= status_code < 300:
                    resp.success()
                else:
                    resp.failure(f"status={status_code}")
        except Exception as exc:  # noqa: BLE001 - 断流/超时按失败计
            events.request.fire(
                request_type="SSE",
                name="query_stream",
                response_time=(time.perf_counter() - start) * 1000,
                response_length=chunks,
                exception=exc,
            )
            return
        ttfb_ms = (first_byte_sec or total) * 1000
        events.request.fire(
            request_type="SSE",
            name="query_stream_ttfb",
            response_time=ttfb_ms,
            response_length=chunks,
            exception=None,
        )
        first_token_ms = (first_delta_sec or total) * 1000
        events.request.fire(
            request_type="SSE",
            name="query_stream_first_token",
            response_time=first_token_ms,
            response_length=chunks,
            exception=None,
        )
        events.request.fire(
            request_type="SSE",
            name="query_stream_total",
            response_time=total * 1000,
            response_length=chunks,
            exception=None,
        )

    @task(1)
    def create_new_session(self) -> None:
        """周期性新建会话，模拟长会话生命周期。"""
        self.session_id = self._create_session()
