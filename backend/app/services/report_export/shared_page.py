"""公开共享页的纯展示逻辑：生成最小只读 HTML，所有用户文本先做 HTML 转义。"""

from __future__ import annotations

import html


def render_shared_message(snapshot: dict) -> str:
    """生成最小只读分享页，并对所有用户文本做 HTML 转义（防 XSS）。

    参数说明：
        snapshot: 共享快照字典（title/question/answer）。
    返回：
        完整 HTML 页面字符串；不包含原会话元数据与本地路径。
    """
    title = html.escape(str(snapshot.get("title") or "气象灾害问答"))
    question = html.escape(str(snapshot.get("question") or ""))
    answer = html.escape(str(snapshot.get("answer") or ""))
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>{title}</title>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>body{margin:0;background:#fbfbfa;color:#292927;"
        "font:15px/1.75 system-ui,sans-serif}"
        "main{max-width:780px;margin:auto;padding:48px 22px}h1{font-size:22px}"
        ".q{background:#eeeeec;border-radius:14px;padding:10px 14px;margin:22px 0;"
        "white-space:pre-wrap}.a{white-space:pre-wrap;overflow-wrap:anywhere}"
        "</style></head><body><main>"
        f"<h1>{title}</h1><div class='q'>{question}</div>"
        f"<div class='a'>{answer}</div></main></body></html>"
    )
