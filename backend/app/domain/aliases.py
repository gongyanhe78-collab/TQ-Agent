"""运行期共享别名契约：指标/灾种/区域别名与地点问句触发词。

意图解析与 PG 子 Agent 反思共用同一份映射，避免两处维护不一致。
"""

from __future__ import annotations

# 指标别名 → 契约指标 code（解决“温度最高”匹配不到“最高气温”的问题）。
METRIC_ALIASES: dict[str, str] = {
    "温度最高": "temp_max",
    "最高气温": "temp_max",
    "最高温度": "temp_max",
    "哪里最热": "temp_max",
    "哪个市最热": "temp_max",
    "哪个市温度最高": "temp_max",
    "最大风速": "wind_gust_max_speed",
    "极大风速": "wind_gust_max_speed",
    "过程最大降水量": "precipitation_total_max",
    "最大降水量": "precipitation_total_max",
    "最大小时雨强": "hourly_max_rain_intensity",
    "最低气温": "temp_min",
}

# 灾种别名 → 标准灾种。
DISASTER_ALIASES: dict[str, str] = {
    "高温": "高温",
    "暴雨": "暴雨",
    "雷暴大风": "雷暴大风",
    "沙尘": "沙尘",
    "寒潮": "寒潮",
}

# 区域别名 → 标准区域名（省名/别名/城市）。
REGION_ALIASES: dict[str, str] = {
    "山西": "山西",
    "山西省": "山西省",
    "全省": "全省",
    "晋北": "晋北",
    "山西北部": "山西北部",
    "山西中部": "山西中部",
    "晋南": "晋南",
    "山西南部": "山西南部",
}

# 地点问句触发词：命中即标记 location_question，作为升级 Milvus 的信号。
LOCATION_QUESTION_TERMS: tuple[str, ...] = (
    "哪个市", "哪个县", "哪个站", "哪里", "何处", "哪个地方", "在哪", "出现在哪",
)
