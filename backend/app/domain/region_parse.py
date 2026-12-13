"""预警/过程区域解析：把区域原文展开为 11 市集合（零依赖，纯函数）。

口径说明（业务已确认）：
    1. 预警区域中出现城市名即算覆盖该市（"朔州东北部" = 覆盖朔州全市）；
    2. "全省/山西省"等别名 = 覆盖全部 11 市；
    3. 区域别名（晋北/山西中部…）按 AREA_ALIASES 展开为其覆盖市；
    4. 过程区域（case_region）同样展开，全省覆盖计入全部 11 市。
"""

from __future__ import annotations

import re

from .taxonomy import (
    AREA_ALIASES,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    expand_area,
)

# 文本片段分隔符：中文顿号、逗号、分号、句号与空白。
_SEGMENT_SPLIT_RE = re.compile(r"[、，,；;。.\s]+")


def parse_warning_cities(area_text: str) -> set[str]:
    """解析预警区域原文为 11 市集合。

    规则（优先级从高到低）：
        1. 文本含全省别名（全省/山西省/山西全省/山西）→ 返回全部 11 市；
        2. 按标点切分为片段，逐片段解析：
           - 片段含城市名（含"朔州东北部""太原北部"等方位修饰）→ 该市计入；
           - 片段为区域别名（晋北/山西中部/东北部等）→ 展开为其覆盖市。

    参数说明：
        area_text: 预警区域原文，如 "大同市、朔州东北部、太原市北部"。
    返回：
        覆盖的 11 市名集合（可为空集）。
    """
    text = str(area_text or "").strip()
    if not text:
        return set()
    # 明确全省别名（全省/山西省/山西全省）出现即覆盖全部市。
    # 注意："山西"单独不作为 substring 判断，否则会误匹配"山西中部"等区域别名；
    # 独立"山西"片段在下方逐片段判断。
    if any(alias in text for alias in ("全省", "山西省", "山西全省")):
        return set(SHANXI_CITIES)
    cities: set[str] = set()
    for segment in _SEGMENT_SPLIT_RE.split(text):
        segment = segment.strip()
        if not segment:
            continue
        # 独立"山西"片段视为全省（如"山西。"、"山西，"）。
        if segment in PROVINCE_ALIASES:
            return set(SHANXI_CITIES)
        # 城市名优先：片段含城市名即认为覆盖该市（方位修饰不影响）。
        city_hits = [city for city in SHANXI_CITIES if city in segment]
        if city_hits:
            cities.update(city_hits)
            continue
        # 区域别名展开（如 "晋北"、"山西中部"、"东北部" 独立成段）。
        for alias, members in AREA_ALIASES.items():
            if alias in segment:
                cities.update(members)
                break
    return cities


def expand_case_cities(region_names: list[str]) -> set[str]:
    """把过程区域名称列表展开为 11 市集合（含全省覆盖）。

    参数说明：
        region_names: case_region 的规范区域名称列表，
            如 ["山西", "晋北", "太原"] 或 ["晋中"]。
    返回：
        覆盖的 11 市名集合；无法识别时返回空集。
    """
    cities: set[str] = set()
    for name in region_names or []:
        expanded = expand_area(str(name).strip())
        if expanded:
            cities.update(expanded)
            continue
        # 兜底：原文里出现城市名（如自定义区域标签）。
        city_hits = [city for city in SHANXI_CITIES if city in str(name)]
        cities.update(city_hits)
    return cities
