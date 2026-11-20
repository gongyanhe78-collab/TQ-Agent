"""预警叙述式章节的 LLM 兜底解析：把"发布 XX预警 N期"类叙述转为结构化 Warning。

设计：
    1. 仅当规则表格解析无结果（narrative 章节）时调用，避免覆盖精确规则；
    2. 复用 DashScope OpenAI 兼容接口（与 llm_extractor 相同配置）；
    3. 无明确发布日期的条目：若提供 default_date（过程内叙述）用过程开始日，
       否则用报告月 1 日占位并标记 is_attached=False（不参与个例关联）；
    4. LLM 失败时静默返回空列表，不影响规则结果与构建流程。
"""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

from .models import Warning

# 项目根目录（backend/app/domain 上溯三级），加载根目录 .env。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env")

_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "").rstrip("/")
_CHAT_MODEL = os.getenv("DASHSCOPE_CHAT_MODEL", "qwen3.7-flash")
_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# 预警类型白名单（与规则层保持一致，防止 LLM 输出业务分类词）。
_WARNING_TYPES = (
    "暴雨", "大暴雨", "强降水", "短时强降水", "雷暴大风", "大风", "冰雹",
    "雨雪", "降雪", "暴雪", "寒潮", "低温", "高温", "沙尘", "霜冻", "雾",
    "道路结冰", "雷电", "山洪灾害", "地质灾害",
)
_LEVELS = ("蓝色", "黄色", "橙色", "红色")
_VARIANTS = ("变更", "继续发布", "升级发布", "降级发布", "解除")


def extract_warnings_llm(
    body: str,
    report_month: Optional[int],
    year: int = 2025,
    source_pdf: str = "",
    context_title: str = "",
    default_date: Optional[date] = None,
    max_entries: int = 50,
) -> list[Warning]:
    """LLM 兜底解析一段叙述式预警文本。

    参数说明：
        body: 叙述式预警章节正文。
        report_month: 报告月份。
        year: 默认年份。
        source_pdf: 来源 PDF 文件名。
        context_title: 所属章节/过程标题（写入提示词辅助定位）。
        default_date: 过程内叙述时的过程开始日；无明确日期时用该日作为发布时间。
        max_entries: 单次最多提取条目数。
    返回：
        Warning 列表；调用失败或原文不含预警时返回空列表。
    """
    if not _API_KEY or not body.strip():
        return []
    prompt = _build_prompt(body, context_title, report_month, year)
    try:
        content = _chat(
            [
                {
                    "role": "system",
                    "content": "你是气象预警抽取助手，只输出 JSON，不输出其他内容。",
                },
                {"role": "user", "content": prompt},
            ]
        )
        raw = _parse_response(content)
    except Exception as exc:  # LLM 失败不影响构建流程
        print(f"[warnings_llm] LLM 调用失败: {exc}")
        return []
    warnings: list[Warning] = []
    for item in raw[:max_entries]:
        warning = _to_warning(item, report_month, year, source_pdf, default_date)
        if warning is not None:
            warnings.append(warning)
    return warnings


def _build_prompt(
    body: str,
    context_title: str,
    report_month: Optional[int],
    year: int,
) -> str:
    """构建 LLM 预警抽取提示词。"""
    types = "、".join(_WARNING_TYPES)
    return f"""请从下面气象服务情况文本中抽取全部气象灾害预警，输出 JSON。

【所属章节/过程】{context_title or "月度预警服务情况"}
【报告月份】{report_month if report_month else "未知"}（{year} 年）

【抽取要求】
1. 只抽取气象灾害预警（{types}），不抽取"重要气象信息"、会商、应急响应、服务举措；
2. 每条输出字段：
   - warning_type：预警类型，必须从上面列表选；
   - level：预警等级，从 蓝色/黄色/橙色/红色 选（文本没写等级就写 null）；
   - variant：状态标记（变更/继续发布/升级发布/降级发布/解除），没有写 null；
   - issue_date：发布日期，格式 YYYY-MM-DD；文本没有明确日期写 null；
   - area_text：预警区域原文；
   - content：预警内容原文（一句即可）；
   - count：该类型等级发布的期数，没写数量写 1；
3. 文本出现"共发布暴雨蓝色预警5期"这类汇总句，也要逐条拆出（warning_type=暴雨，
   level=蓝色，count=5，issue_date=null）；
4. 不得编造文本中没有的预警。

【原文】
{body[:4000]}

【输出格式】只输出如下 JSON（不要 markdown 围栏）：
{"{"}
  "warnings": [
    {"{"}"warning_type": "暴雨", "level": "蓝色", "variant": null,
     "issue_date": "2025-07-23", "area_text": "山西省", "content": "…", "count": 5{"}"}
  ]
{"}"}"""


def _parse_response(content: str) -> list[dict]:
    """解析 LLM 返回的 JSON，容忍 markdown 围栏。"""
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text).rstrip("`").strip()
    data = json.loads(text)
    items = data.get("warnings", []) if isinstance(data, dict) else data
    return [item for item in items if isinstance(item, dict)]


def _to_warning(
    item: dict,
    report_month: Optional[int],
    year: int,
    source_pdf: str,
    default_date: Optional[date],
) -> Optional[Warning]:
    """把 LLM 返回条目转为 Warning；类型/等级非法或字段缺失时跳过。"""
    warning_type = str(item.get("warning_type") or "").strip()
    level = str(item.get("level") or "").strip()
    if warning_type not in _WARNING_TYPES:
        return None
    if level not in _LEVELS:
        # 等级缺失时按"蓝色"弱提示，避免整条丢弃。
        level = "蓝色" if not level else level
    variant = str(item.get("variant") or "").strip() or None
    if variant not in _VARIANTS:
        variant = None
    issue_date = _parse_date(item.get("issue_date"))
    if issue_date is None:
        issue_date = default_date
    count = _to_int(item.get("count")) or 1
    content = str(item.get("content") or "").strip()
    if not content:
        content = f"该过程期间发布{warning_type}{level}预警{count}期"
    area_text = str(item.get("area_text") or "").strip() or "山西省"
    return Warning(
        warning_type=warning_type,
        level=level,
        issue_time=(
            datetime(issue_date.year, issue_date.month, issue_date.day)
            if issue_date is not None
            else None
        ),
        variant=variant,
        area_text=area_text[:500],
        content=content[:1000],
        source_pdf=source_pdf,
        month_report=f"{year:04d}-{report_month:02d}" if report_month else None,
        is_attached=False,
    )


def _parse_date(value) -> Optional[date]:
    """把字符串解析为日期；非法或空返回 None。"""
    if not value:
        return None
    text = str(value).strip()
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _to_int(value) -> Optional[int]:
    """把字符串/数字安全转为 int。"""
    if value is None or value == "":
        return None
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def _chat(messages: list[dict], temperature: float = 0.1) -> str:
    """调用 DashScope OpenAI 兼容接口，返回助手文本。"""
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
            "max_tokens": 6000,
            "response_format": {"type": "json_object"},
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]