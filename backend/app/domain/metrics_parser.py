"""指标解析：按主题词 + 数字正则从过程文本中抽取指标值（规则为主）。"""

from __future__ import annotations

import re

from .models import CaseMetricValue

# 主题词 → 指标 code 映射（句子中出现主题词时，把句中数字归入对应指标）。
# 顺序无关，扫描时按词长降序保证长词（如"极大风速"）优先于子串。
METRIC_KEYWORD_MAP: dict[str, str] = {
    "平均降水量": "precipitation_avg",
    "过程最大降水量": "precipitation_total_max",
    "极大风速": "wind_gust_max_speed",
    "风速": "wind_gust_max_speed",
    "最大风速": "wind_max_speed",
    "最大小时雨强": "hourly_max_rain_intensity",
    "小时雨强": "hourly_max_rain_intensity",
    "雨强": "hourly_max_rain_intensity",
    "降水量": "precipitation_total_range",
    "降水": "precipitation_total_range",
    "过程降温幅度": "temp_drop_total_range",
    "降温": "temp_drop_total_range",
    "最低气温": "temp_min",
    "最高气温": "temp_max",
    "积雪深度": "snow_depth_max",
    "能见度": "visibility_min",
    "高温": "temp_max",
    "雷暴大风": "wind_gust_max_speed",
    "短时强降水": "short_duration_heavy_rain_hours",
    "大风": "wind_gust_max_speed",
    "风力等级": "wind_gust_max_scale",
    "风力": "wind_gust_max_scale",
    "CAPE": "cape_max",
    "K 指数": "k_index_max",
    "BLI": "bli_min",
    "风切变": "wind_shear_0_6km",
    "DCAPE": "dcape_max",
    "SI 指数": "si_index",
    "TT 指数": "tt_index",
    "T85": "t85",
    "湿球零度层": "wbz",
}

# 统计形态 → 计数类指标映射：主题词命中统计句（共 N 站/县市）时改用计数指标。
COUNT_METRIC_MAP: dict[str, str] = {
    "precipitation_total_range": "precipitation_county_count",
    "temp_min": "temp_below_0_count",
    "temp_max": "temp_ge_35_count",
    "snow_depth_max": "snow_ge_5_count",
    "wind_gust_max_speed": "wind_speed_ge_threshold_count",
}

# 带单位的数值（数字后必须紧跟气象单位，避免"1 月""117 个县"等噪音）。
# 单位不含 h：否则 24h/48h/700hPa 会被误匹配成指标值。
_UNIT_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(mm|毫米|m/s|℃|度|km|cm|J/kg|级)"
)
# 区间形态："0.1～23.5 毫米" / "8～12℃"（分隔符：～ ~ - 至）。
_RANGE_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:～|~|－|-|至)\s*(-?\d+(?:\.\d+)?)\s*(mm|毫米|m/s|℃|度|km|cm|J/kg|级)"
)
# 数值单位正则（不含"级"）：用于等级句中同时提取风速等数值。
_VALUE_UNIT_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(mm|毫米|m/s|℃|度|km|cm|J/kg)"
)
# 等级形态："达到 X 级" / "X 级"。
_SCALE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*级")
# 等级阈值统计："X 级以上的有 N 站" / "风力在 X 级及以上的有 N 站"。
_LEVEL_STAT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*级(?:以上|及以上)\s*的?有?\s*(\d+)\s*站"
)
# 统计形态："共 N 站/县市/县（市、区）"。
_COUNT_RE = re.compile(r"共\s*(\d+)\s*(?:站|个|县市|县（市、区）)")
# 阈值形态："X 级以上" / "≥X"。
_THRESHOLD_RE = re.compile(r"(?:≥|大于等于|达到)?\s*(-?\d+(?:\.\d+)?)\s*(?:级|m/s|mm|℃|cm)\s*以上")
# 积雪阈值统计："积雪深度≥5cm 的有8站"。
_SNOW_GE_RE = re.compile(
    r"积雪深度\s*(?:≥|大于等于|≧|>=)\s*(\d+(?:\.\d+)?)\s*cm.*?(?:有)?\s*(\d+)\s*站"
)
# 极大风等级区间："6-8级" / "9～10级"。
_WIND_LEVEL_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-～~]\s*(\d+(?:\.\d+)?)\s*级"
)
# 地点形态：全角/半角括号内地点，或"出现在/位于 X"。
_LOCATION_RE = re.compile(r"[（(]([\u4e00-\u9fa5]{2,8})[）)]|(?:出现在|位于)\s*([\u4e00-\u9fa5]{2,8})")

# 模式检验、可降水量等不是个例灾害实况指标，直接跳过。
_NOISE_KEYWORDS = (
    "整层可降水量",
    "可降水量",
    "TS 评分",
    "模式预报",
    "准确率检验",
    "晴雨预报",
    "CMA_",
    "ECMWF",
)


def extract_metrics(text: str) -> list[CaseMetricValue]:
    """从过程文本中抽取全部指标值（规则为主的基础版）。

    参数说明：
        text: 过程正文纯文本。
    返回：
        CaseMetricValue 列表，按出现顺序；去重键为
        指标 code + 数值 + 区间 + 等级 + 地点。
    """
    results: list[CaseMetricValue] = []
    seen: set[str] = set()
    for line in _split_lines(text):
        if any(keyword in line for keyword in _NOISE_KEYWORDS):
            continue
        if "平均风力" in line:
            continue
        range_metrics = _extract_wind_level_ranges(line)
        if range_metrics:
            for metric in range_metrics:
                key = f"{metric.metric_code}|{metric.scale}|{metric.source_text}"
                if key not in seen:
                    seen.add(key)
                    results.append(metric)
            continue
        code = _match_keyword(line)
        if code is None:
            continue
        metric = _build_metric(code, line)
        if metric is None:
            continue
        key = (
            f"{code}|{metric.value}|{metric.min_value}|{metric.max_value}"
            f"|{metric.scale}|{metric.threshold}|{metric.stat_count}|{metric.location}"
        )
        if key in seen:
            continue
        seen.add(key)
        results.append(metric)
    return results


def _extract_wind_level_ranges(line: str) -> list[CaseMetricValue]:
    """抽取“极大风/山区”的多个等级区间。"""
    if not any(keyword in line for keyword in ("极大风", "山区")):
        return []
    if any(keyword in line for keyword in ("站", "县市")):
        return []
    return [
        CaseMetricValue(
            metric_code="wind_gust_max_scale",
            scale=f"{lower}-{upper} 级",
            source_text=line,
        )
        for lower, upper in _WIND_LEVEL_RANGE_RE.findall(line)
    ]


def _split_lines(text: str) -> list[str]:
    """按句号/逗号/分号/换行切分文本为候选句子，过滤过短行。

    按逗号切分可把"1 月 11 日 08 时，全省各地最低气温…"中的
    日期前缀与指标句分离，减少日期数字对指标值的干扰。
    """
    lines = []
    for part in re.split(r"[。；;，,\n]", text):
        part = part.strip()
        if len(part) >= 4:
            lines.append(part)
    return lines


def _match_keyword(line: str) -> str | None:
    """扫描句子，返回命中的第一个指标 code（长词优先）。"""
    for keyword in sorted(METRIC_KEYWORD_MAP, key=len, reverse=True):
        if keyword in line:
            return METRIC_KEYWORD_MAP[keyword]
    return None


def _build_metric(code: str, line: str) -> CaseMetricValue | None:
    """按句子形态构造指标值；无可信数字时返回 None。

    形态判定优先级：区间 > 等级 > 统计 > 单值。
    所有数字必须绑定气象单位（或为等级/统计形态），
    避免"1 月""117 个县"等非指标数字被误抽。
    """
    metric = CaseMetricValue(metric_code=code, source_text=line)

    # 0) 积雪阈值统计：积雪深度≥5cm 的有8站。
    snow_m = _SNOW_GE_RE.search(line)
    if snow_m:
        metric.metric_code = "snow_ge_5_count"
        metric.threshold = float(snow_m.group(1))
        metric.stat_count = int(snow_m.group(2))
        _fill_location_and_scope(metric, line)
        return metric

    # 1) 区间形态：数字～数字 + 单位（如 "0.1～23.5 毫米"）
    range_m = _RANGE_RE.search(line)
    if range_m:
        metric.min_value = float(range_m.group(1))
        metric.max_value = float(range_m.group(2))
        metric.value = metric.max_value
        _fill_location_and_scope(metric, line)
        return metric

    # 2) 等级阈值统计：X 级以上的有 N 站（如 "12 级以上的有 4 站"）
    level_stat_m = _LEVEL_STAT_RE.search(line)
    if level_stat_m:
        metric.metric_code = "wind_speed_ge_threshold_count"
        metric.threshold = float(level_stat_m.group(1))
        metric.stat_count = int(level_stat_m.group(2))
        _fill_location_and_scope(metric, line)
        return metric

    # 3) 统计形态优先于等级，避免“5级以上大风”被误抽为风力等级。
    count_m = _COUNT_RE.search(line)
    if count_m:
        metric.metric_code = COUNT_METRIC_MAP.get(code, code)
        if metric.metric_code == "temp_below_0_count" and "0℃" not in line:
            return None
        if metric.metric_code == "temp_ge_35_count" and "35℃" not in line:
            return None
        if metric.metric_code == "temp_drop_total_range":
            return None
        metric.stat_count = int(count_m.group(1))
        thr_m = _THRESHOLD_RE.search(line)
        if thr_m:
            metric.threshold = float(thr_m.group(1))
        _fill_location_and_scope(metric, line)
        return metric

    # 4) 等级形态：X 级（如 "达到 8 级"）；同句含数值时一并记录（如 "39.7m/s（13级）"）
    scale_m = _SCALE_RE.search(line)
    if scale_m:
        metric.scale = f"{scale_m.group(1)} 级"
        value_m = _VALUE_UNIT_RE.search(line)
        if value_m:
            metric.value = float(value_m.group(1))
        _fill_location_and_scope(metric, line)
        return metric

    # 5) 单值形态：带单位的数字（如 "极大风速 39.7 m/s"）
    unit_m = _UNIT_RE.search(line)
    if unit_m:
        metric.value = float(unit_m.group(1))
        _fill_location_and_scope(metric, line)
        return metric

    return None


def _fill_location_and_scope(metric: CaseMetricValue, line: str) -> None:
    """补充地点与统计范围到指标值对象。"""
    loc_m = _LOCATION_RE.search(line)
    if loc_m:
        metric.location = loc_m.group(1) or loc_m.group(2)
    if "全省" in line:
        metric.stat_scope = "全省"
