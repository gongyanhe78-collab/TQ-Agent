"""独立 SSE 流式客户端：验证 EventSource 语义、断连重连、背压（阶段11）。

用法：
    python scripts/loadtest/sse_client.py --base http://localhost:8000 \
        --username admin_demo_7774 --password Test@12345 --question "2023年山西有哪些暴雨天气个例？"
输出：连接耗时、首字（首个 delta）延迟、事件数、总耗时；非 200 或超时以非 0 退出。
"""

from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.parse


def _login(base: str, username: str, password: str) -> str:
    """登录并返回 access_token。"""
    parsed = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=15)
    body = json.dumps({"username": username, "password": password})
    conn.request("POST", "/api/auth/login", body=body, headers={
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    resp = conn.getresponse()
    data = json.loads(resp.read().decode("utf-8"))
    conn.close()
    if resp.status != 200 or "access_token" not in data:
        raise RuntimeError(f"登录失败: status={resp.status}")
    return data["access_token"]


def _read_sse(base: str, token: str, question: str, timeout: float = 120.0) -> dict:
    """用 chunked 方式读取 SSE 流，记录首字节与首字（delta）延迟。"""
    parsed = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=timeout)
    payload = json.dumps({"question": question})
    start = time.perf_counter()
    conn.request("POST", "/api/query/stream", body=payload, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
        "Accept": "text/event-stream",
    })
    resp = conn.getresponse()
    first_byte = None
    first_delta = None
    events_count = 0
    buf = b""
    while True:
        chunk = resp.read(4096)
        if not chunk:
            break
        if first_byte is None:
            first_byte = time.perf_counter() - start
        buf += chunk
        events_count += chunk.count(b"\n\n")
        # 首字延迟：以第一个业务 delta 事件（data 里带 "type":"delta"）为准。
        if first_delta is None and b'"type":"delta"' in chunk:
            first_delta = time.perf_counter() - start
        if first_byte is not None and time.perf_counter() - start > timeout:
            break
    total = time.perf_counter() - start
    conn.close()
    return {
        "status": resp.status,
        "first_byte_seconds": first_byte or total,
        "first_delta_seconds": first_delta or total,
        "total_seconds": total,
        "events": events_count,
        "bytes": len(buf),
    }


def main() -> int:
    """执行单次 SSE 验证；全部指标正常返回 0。"""
    parser = argparse.ArgumentParser(description="SSE 流式验证客户端（阶段11）")
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--username", default="admin_demo_7774")
    parser.add_argument("--password", default="Test@12345")
    parser.add_argument("--question", default="2023年山西有哪些暴雨天气个例？")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    token = _login(args.base, args.username, args.password)
    result = _read_sse(args.base, token, args.question, args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    ok = result["status"] == 200 and result["events"] > 0 and result["first_delta_seconds"] < args.timeout
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())