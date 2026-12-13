# -*- coding: utf-8 -*-
"""P1 单元测试：/api/query 改 async + asyncio.to_thread 后 request_id 上下文贯穿。

说明：
    - answer_query 必须是协程函数（async def），否则 FastAPI 不会调度到事件循环，
      也不会经 asyncio.to_thread 搬运 middleware 设置的 ContextVar；
    - asyncio.to_thread 会拷贝当前上下文到工作线程，使 set_request_id 设置的
      request_id 在 worker 线程内可见（Langfuse 埋点贯穿的关键）。
"""
from __future__ import annotations

import asyncio
import inspect
import unittest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.api.routes.query import answer_query
from app.core.langfuse import current_request_id, set_request_id


class QueryRouteTracingTest(unittest.TestCase):
    """/api/query 路由层埋点贯穿测试。"""

    def test_answer_query_is_async(self):
        """answer_query 必须是 async def（配合 asyncio.to_thread 搬运上下文）。"""
        self.assertTrue(inspect.iscoroutinefunction(answer_query))

    def test_to_thread_copies_request_id_context(self):
        """asyncio.to_thread 应把 middleware 设置的 request_id 拷贝进工作线程。"""
        async def scenario() -> str:
            # 模拟 middleware：在事件循环线程设置 request_id
            set_request_id("req-trace-abc")

            def read_in_worker() -> str:
                # 工作线程内读取，验证上下文被拷贝
                return current_request_id()

            return await asyncio.to_thread(read_in_worker)

        self.assertEqual(asyncio.run(scenario()), "req-trace-abc")


if __name__ == "__main__":
    unittest.main()
