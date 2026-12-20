"""构建期领域抽取共用的 DashScope OpenAI 兼容传输层。"""

from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# 项目根目录（backend/app/domain 上溯三级），加载根目录 .env。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env")

_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "").rstrip("/")
_CHAT_MODEL = os.getenv("DASHSCOPE_CHAT_MODEL", "qwen3.7-flash")
_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")


def has_dashscope_api_key() -> bool:
    """返回当前进程是否配置了 DashScope API Key。"""
    return bool(_API_KEY)


def chat_json_completion(
    messages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 6000,
) -> str:
    """调用 DashScope OpenAI 兼容接口并返回助手文本。

    参数说明：
        messages: OpenAI 消息列表。
        temperature: 采样温度（抽取任务用低温度保证稳定）。
        max_tokens: 单次响应最大 token 数。
    返回：
        助手返回的 JSON 文本内容。
    """
    resp = requests.post(
        f"{_BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": _CHAT_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]
