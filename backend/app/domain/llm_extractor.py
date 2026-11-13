"""LLM 指标抽取：结合上下文语义抽取指标值（规则层的补充与兜底）。

设计：
    1. 规则层（metrics_parser）负责"精确数字锚点"——可单测、防幻觉；
    2. LLM 层负责"语义覆盖"——跨句关联（指标名在前、数值在后）、
       变体句式（多级大风站数、多日能见度等）由 LLM 补抽；
    3. 合并器以规则值为锚点优先，LLM 只补新增，带原文引用。
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

from .disaster_profile import profile_for_disasters
from .chunking import metric_source_text
from .metrics_parser import extract_metrics
from .models import CaseMetricValue, ParsedCase
from .taxonomy import METRIC_DEFINITIONS

# 项目根目录（backend/app/domain 上溯三级），加载根目录 .env。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(_PROJECT_ROOT / ".env")

_BASE_URL = os.getenv("DASHSCOPE_BASE_URL", "").rstrip("/")
_CHAT_MODEL = os.getenv("DASHSCOPE_CHAT_MODEL", "qwen3.7-flash")
_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# 抽取结果最大 token（qwen3.7-flash 上下文充足，输出指标列表）。
_MAX_TOKENS = 6000


def extract_metrics_hybrid(case: ParsedCase, use_llm: bool = True) -> list[CaseMetricValue]:
    """规则 + LLM 混合抽取一个过程的指标值。

    参数说明：
        case: 解析后的个例（full_text 为完整正文）。
        use_llm: 是否调用 LLM；False 时仅用规则（用于评估对比）。
    返回：
        合并后的指标值列表（规则锚点在前，LLM 增量在后）。
    """
    body = metric_source_text(case)
    rule_metrics = extract_metrics(body)
    if not use_llm or not _API_KEY or not body:
        return rule_metrics
    try:
        prompt = build_prompt(case, body)
        content = _chat([
            {"role": "system", "content": "你是气象指标抽取助手，只输出 JSON，不输出其他内容。"},
            {"role": "user", "content": prompt},
        ])
        llm_metrics = parse_llm_response(content)
    except Exception as exc:  # LLM 失败不影响规则结果
        print(f"[llm_extractor] LLM 调用失败: {exc}")
        llm_metrics = []
    return merge_metrics(rule_metrics, llm_metrics)


def build_prompt(case: ParsedCase, body: str) -> str:
    """构建 LLM 指标抽取提示词。

    参数说明：
        case: 解析后的个例（含标题、灾种）。
        body: 过程完整正文。
    返回：
        提示词文本。
    """
    disasters = [d.disaster_name for d in case.disasters if d.is_primary]
    if not disasters:
        disasters = [d.disaster_name for d in case.disasters]
    focus = profile_for_disasters(disasters)
    metric_lines = "\n".join(
        f"- {code}: {name}（类别={category}，单位={unit}，形态={vtype}）"
        for code, (name, category, unit, vtype) in METRIC_DEFINITIONS.items()
    )
    return f"""请从下面天气过程全文里抽取全部指标值，输出 JSON。

【过程标题】{case.case.title}
【过程年份】{case.case.year or "未知"}
【灾种】{", ".join(disasters) or "未知"}
【重点关注指标（提示，非限制）】{", ".join(focus) or "无"}

【指标字典（metric_code 只能从这里选）】
{metric_lines}

【抽取要求】
1. 结合上下文语义抽取：指标名称可能在前面、数值在后面隔了几句（例如"出现8级以上大风…最大值出现在XX，达到34.5m/s，风力等级达12级"），必须跨句关联；
2. 指标名与数值必须对应，数值须能在原文找到，不得编造；
3. 同一指标可有多条（如多日能见度、多级大风站数、多日降温、国家站/区域站分别统计）；
4. 统计类（"共N站出现X级以上大风"、"X级以上的有N站"、"风力在X级及以上的有N站"）一律用 wind_speed_ge_threshold_count，记录 threshold（级数）与 stat_count（站数）；
5. 极值记录 location（站点/区域）与 occurred_on：原文有明确年份则用该日期，只有月日没有年份时一律用过程年份 {case.case.year or "未知"}；若数值出自日界统计区间（如"28日08时-29日08时"），occurred_on 取区间开始日（如 28 日）；等级用 scale 字段（如"12级"、"8-10级"，不加空格）；
6. 计数类指标（暴雨站数 rainstorm_station_count、短时强降水站次 short_duration_heavy_rain_hours、降水县数 precipitation_county_count 等）的数量一律填 stat_count 字段，不要填 value；
7. 指标语义区分：
   - 最大风速 wind_max_speed（平均风极值，如"最大五台山中台18.4m/s"）与极大风速 wind_gust_max_speed（阵风极值，如"极大风…最大五台山25.7m/s"）不要混用；
   - 最大降温幅度 temp_drop_max（过程最大降温）与 24h 最大降温 temp_drop_24h_max（单日降温）区分；
   - 平均降水量 precipitation_avg（如"平均降水量超过50mm"）不要并入降水量范围；
   - 单站极值用 precipitation_total_max，区间用 precipitation_total_range；
   - 短时强降水可分多条记录（如"共412站次"、"20-40mm/h的373站次"、"50mm/h以上的14站次"），阈值放 threshold；
8. 只抽取天气实况/过程特征的指标，不要抽取：预报检验（TS评分、空报漏报）、模式对比与评分、预警发布条数、会商次数、图注文字；
9. 没有明确数值的指标不输出；不确定的标 confidence=0.5 并在 source_text 注明。

【过程全文】
{body}

【输出格式】只输出如下 JSON（不要 markdown 围栏）：
{"{"}
  "metrics": [
    {"{"}
      "metric_code": "指标code",
      "value": 数值或null,
      "min_value": 区间下限或null,
      "max_value": 区间上限或null,
      "scale": "等级或null",
      "threshold": 统计阈值或null,
      "stat_count": 站数或null,
      "location": "站点/区域或null",
      "occurred_on": "YYYY-MM-DD 或 null",
      "confidence": 0.9,
      "source_text": "原文引用片段"
    {"}"}
  ]
{"}"}
"""


def _chat(messages: list[dict], temperature: float = 0.1) -> str:
    """调用 DashScope OpenAI 兼容接口，返回助手文本。

    参数说明：
        messages: OpenAI 消息列表。
        temperature: 采样温度（抽取任务用低温度保证稳定）。
    返回：
        助手返回的文本内容。
    """
    resp = requests.post(
        f"{_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {_API_KEY}", "Content-Type": "application/json"},
        json={
            "model": _CHAT_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": _MAX_TOKENS,
            "response_format": {"type": "json_object"},
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def parse_llm_response(content: str) -> list[CaseMetricValue]:
    """解析 LLM 返回的 JSON，转成 CaseMetricValue 列表。

    参数说明：
        content: LLM 返回文本（可能带 markdown 围栏）。
    返回：
        指标值列表；无效 metric_code 被过滤。
    """
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text).rstrip("`").strip()
    data = json.loads(text)
    # 计数类指标：数量必须落在 stat_count，若模型误放 value 则自动归位。
    count_codes = {
        "rainstorm_station_count", "heavy_rainstorm_station_count",
        "short_duration_heavy_rain_hours", "precipitation_county_count",
        "temp_below_0_count", "temp_below_neg20_count", "temp_ge_35_count",
        "temp_37_40_count", "snow_ge_5_count", "wind_speed_ge_threshold_count",
        "wind_county_ge_5",
    }
    metrics: list[CaseMetricValue] = []
    for item in data.get("metrics", []) or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("metric_code") or "").strip()
        if code not in METRIC_DEFINITIONS:
            continue
        metric = CaseMetricValue(
            metric_code=code,
            value=_to_float(item.get("value")),
            min_value=_to_float(item.get("min_value")),
            max_value=_to_float(item.get("max_value")),
            scale=_to_str(item.get("scale")),
            threshold=_to_float(item.get("threshold")),
            stat_count=_to_int(item.get("stat_count")),
            location=_to_str(item.get("location")),
            occurred_on=_to_date(item.get("occurred_on")),
            source_text=_to_str(item.get("source_text")) or "",
        )
        if (
            metric.metric_code == "wind_gust_max_speed"
            and re.match(
                r"^\s*最大(?!值|出现在|达到)[^\d]{1,20}-?\d+(?:\.\d+)?\s*m/s",
                metric.source_text,
            )
        ):
            metric.metric_code = "wind_max_speed"
        if (
            metric.metric_code == "wind_max_speed"
            and ("最大出现在" in metric.source_text or "最大值出现在" in metric.source_text)
        ):
            metric.metric_code = "wind_gust_max_speed"
        if (
            metric.metric_code == "wind_gust_max_speed"
            and metric.value is None
            and metric.scale
            and not any(keyword in metric.source_text for keyword in ("县市", "站"))
        ):
            metric.metric_code = "wind_gust_max_scale"
        if (
            metric.metric_code == "temp_drop_24h_max"
            and not any(
                keyword in metric.source_text
                for keyword in ("24h", "24 小时", "较前一日", "前一日")
            )
        ):
            metric.metric_code = "temp_drop_max"
        # 计数类指标：value 为整数且未填 stat_count 时，把 value 归位到 stat_count。
        if (
            code in count_codes
            and metric.stat_count is None
            and metric.value is not None
            and metric.value == int(metric.value)
        ):
            metric.stat_count = int(metric.value)
            metric.value = None
        if (
            metric.metric_code == "wind_county_ge_5"
            and metric.threshold is not None
            and abs(metric.threshold - 5.0) > 1e-6
        ):
            metric.metric_code = "wind_speed_ge_threshold_count"
        metrics.append(metric)
    return metrics


def merge_metrics(
    rule_metrics: list[CaseMetricValue], llm_metrics: list[CaseMetricValue]
) -> list[CaseMetricValue]:
    """合并规则与 LLM 结果：规则值作锚点优先，LLM 只补新增。

    合并规则：
        1. 与规则同键的 LLM 条目直接跳过（规则为准）；
        2. LLM 条目与规则条目同值、仅补充地点/日期时，补全进规则条目；
        3. 其余 LLM 条目（规则未抽到的）追加到结果。

    参数说明：
        rule_metrics: 规则抽取结果。
        llm_metrics: LLM 抽取结果。
    返回：
        合并列表。
    """
    valid_rule = [m for m in rule_metrics if _is_valid_metric(m)]
    valid_llm = [m for m in llm_metrics if _is_valid_metric(m)]
    merged = list(valid_rule)
    seen = {_dedup_key(m) for m in valid_rule}
    for m in valid_llm:
        key = _dedup_key(m)
        if key in seen:
            continue
        if _merge_into_rule(valid_rule, m):
            continue
        seen.add(key)
        merged.append(m)
    return _expand_wind_level_ranges(merged)


def _expand_wind_level_ranges(metrics: list[CaseMetricValue]) -> list[CaseMetricValue]:
    """把风速条目中的“6-8级/9-10级”展开为等级指标。"""
    expanded: list[CaseMetricValue] = []
    seen_scales: set[str] = set()
    for metric in metrics:
        source = metric.source_text or ""
        ranges = re.findall(
            r"(\d+(?:\.\d+)?)\s*[-～~]\s*(\d+(?:\.\d+)?)\s*级",
            source,
        )
        pseudo_level_speed = (
            metric.metric_code == "wind_gust_max_speed"
            and ranges
            and "m/s" not in source
        )
        if not pseudo_level_speed:
            expanded.append(metric)
        if metric.metric_code != "wind_gust_max_speed" or not ranges:
            continue
        for lower, upper in ranges:
            scale = f"{lower}-{upper} 级"
            key = f"{scale}|{metric.location}|{metric.occurred_on}|{source}"
            if key in seen_scales:
                continue
            seen_scales.add(key)
            expanded.append(
                CaseMetricValue(
                    metric_code="wind_gust_max_scale",
                    scale=scale,
                    location=metric.location,
                    occurred_on=metric.occurred_on,
                    source_text=source,
                )
            )
    return expanded


def _merge_into_rule(rule_metrics: list[CaseMetricValue], m: CaseMetricValue) -> bool:
    """LLM 条目与规则条目同值、仅补充地点/日期时，补全进规则条目。

    参数说明：
        rule_metrics: 规则抽取结果。
        m: LLM 抽取的单个指标值。
    返回：
        是否已合并进规则条目（True 表示无需新增）。
    """
    for r in rule_metrics:
        if not _codes_equivalent(r.metric_code, m.metric_code):
            continue
        if not _same_metric_value(r, m):
            continue
        if not _compatible(r.location, m.location):
            continue
        if not _compatible(r.occurred_on, m.occurred_on):
            continue
        if m.location and not r.location:
            r.location = m.location
        if m.occurred_on and not r.occurred_on:
            r.occurred_on = m.occurred_on
        if m.source_text and not r.source_text:
            r.source_text = m.source_text
        return True
    return False


def _same_metric_value(left: CaseMetricValue, right: CaseMetricValue) -> bool:
    """判断两个条目是否表达同一个核心数值。"""
    if (
        left.value is not None
        and right.value is not None
        and abs(left.value - right.value) < 1e-6
    ):
        return True
    if (
        left.min_value is not None
        and left.max_value is not None
        and right.min_value is not None
        and right.max_value is not None
        and abs(left.min_value - right.min_value) < 1e-6
        and abs(left.max_value - right.max_value) < 1e-6
    ):
        return True
    if right.value is not None and any(
        bound is not None and abs(right.value - bound) < 1e-6
        for bound in (left.min_value, left.max_value)
    ):
        return True
    if left.value is not None and any(
        bound is not None and abs(left.value - bound) < 1e-6
        for bound in (right.min_value, right.max_value)
    ):
        return True
    if (
        left.threshold is not None
        and right.threshold is not None
        and abs(left.threshold - right.threshold) < 1e-6
        and (left.stat_count is None or right.stat_count is None or left.stat_count == right.stat_count)
    ):
        return True
    if (
        left.stat_count is not None
        and right.stat_count is not None
        and left.stat_count == right.stat_count
        and (
            left.threshold is None
            or right.threshold is None
            or abs(left.threshold - right.threshold) < 1e-6
        )
    ):
        return True
    return bool(left.scale and right.scale and left.scale.replace(" ", "") == right.scale.replace(" ", ""))


def _compatible(left: object, right: object) -> bool:
    """元数据一方缺失时兼容，双方都存在时必须相等。"""
    return left is None or right is None or left == right


def _codes_equivalent(left: str, right: str) -> bool:
    """判断两个指标 code 是否属于同一语义组。"""
    if left == right:
        return True
    groups = (
        {"wind_speed_ge_threshold_count", "wind_county_ge_5"},
    )
    return any(left in group and right in group for group in groups)


def _is_valid_metric(metric: CaseMetricValue) -> bool:
    """过滤规则/LLM 中可识别的语义错位与模式检验噪声。"""
    text = metric.source_text or ""
    code = metric.metric_code
    if any(
        keyword in text
        for keyword in ("TS 评分", "模式预报", "准确率检验", "整层可降水量", "可降水量")
    ):
        return False
    if code == "wind_gust_max_speed" and metric.value is None and metric.scale:
        return False
    if code in {"wind_speed_ge_threshold_count", "wind_county_ge_5"}:
        if "风" not in text or "均出现降温" in text:
            return False
    if code == "hourly_max_rain_intensity" and "雪强" in text and "雨强" not in text:
        return False
    if code == "temp_drop_24h_max" and any(
        keyword in text for keyword in ("较前两日", "48h", "48 小时")
    ):
        return False
    if code == "temp_drop_total_range" and any(
        keyword in text for keyword in ("较前一日", "24h", "24 小时")
    ):
        return False
    if code == "temp_drop_total_range" and metric.stat_count is not None:
        return False
    if (
        code == "temp_drop_total_range"
        and metric.value is not None
        and metric.min_value is None
        and metric.max_value is None
        and "站" in text
        and ("大于等于" in text or "以上" in text)
    ):
        return False
    if code == "temp_min" and metric.value is not None:
        temperatures = [
            float(value)
            for value in re.findall(r"(-?\d+(?:\.\d+)?)\s*℃", text)
        ]
        if temperatures and metric.value > min(temperatures) + 1e-6:
            return False
    return True


def _dedup_key(m: CaseMetricValue) -> str:
    """生成指标去重键。"""
    return (
        f"{m.metric_code}|{m.value}|{m.min_value}|{m.max_value}|{m.scale}|"
        f"{m.threshold}|{m.stat_count}|{m.location}|{m.occurred_on}"
    )


def _to_float(value: object) -> Optional[float]:
    """把 JSON 值转 float；空值/非法返回 None。"""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: object) -> Optional[int]:
    """把 JSON 值转 int；空值/非法返回 None。"""
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_str(value: object) -> Optional[str]:
    """把 JSON 值转去除空白字符串；空值返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_date(value: object) -> Optional[date]:
    """把 JSON 值解析为 date；空值/非法返回 None。"""
    if not value:
        return None
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None
