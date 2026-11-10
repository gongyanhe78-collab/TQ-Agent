"""灾种-指标画像：每个灾种重点关注哪些指标（引导抽取与问答聚焦）。"""

from __future__ import annotations

# 灾种 → 关注指标 code 列表。
# 用途：
#   1. 构建期注入 LLM 抽取 Prompt，提示模型"该过程重点找哪些指标"；
#   2. 运行时问答按灾种优先展示对应指标；
#   3. 相似个例匹配按灾种对齐指标维度。
# 注意：这是"提示/优先级"，不是硬性约束——寒潮过程里出现的降水数字照样抽取。
DISASTER_METRIC_PROFILE: dict[str, tuple[str, ...]] = {
    # 降水类
    "暴雨": ("precipitation_total_range", "precipitation_total_max", "hourly_max_rain_intensity",
             "rainstorm_station_count", "short_duration_heavy_rain_hours", "precipitation_county_count"),
    "大暴雨": ("precipitation_total_range", "precipitation_total_max", "hourly_max_rain_intensity",
               "rainstorm_station_count", "heavy_rainstorm_station_count"),
    "强降水": ("precipitation_total_range", "precipitation_total_max", "hourly_max_rain_intensity"),
    "短时强降水": ("hourly_max_rain_intensity", "short_duration_heavy_rain_hours", "precipitation_total_max"),
    # 风类
    "大风": ("wind_gust_max_speed", "wind_gust_max_scale", "wind_max_speed",
             "wind_speed_ge_threshold_count", "wind_scale_distribution"),
    "雷暴大风": ("wind_gust_max_speed", "wind_gust_max_scale", "wind_speed_ge_threshold_count",
               "wind_scale_distribution"),
    "强对流": ("cape_max", "k_index_max", "wind_shear_0_6km", "hourly_max_rain_intensity",
             "wind_gust_max_speed"),
    "冰雹": ("wind_gust_max_speed", "wind_gust_max_scale"),
    # 温度类
    "寒潮": ("temp_drop_total_range", "temp_drop_max", "temp_drop_24h_max", "temp_min"),
    "低温": ("temp_min", "temp_below_0_count", "temp_below_neg20_count"),
    "霜冻": ("temp_min", "temp_drop_total_range"),
    "高温": ("temp_max", "temp_ge_35_count", "temp_37_40_count"),
    # 降雪类
    "降雪": ("precipitation_total_range", "snow_depth_max", "snow_depth_range", "snow_ge_5_count"),
    "雨雪": ("precipitation_total_range", "snow_depth_max", "snow_depth_range"),
    "暴雪": ("precipitation_total_range", "snow_depth_max", "snow_ge_5_count"),
    # 能见度类
    "沙尘": ("visibility_min",),
    "雾": ("visibility_min",),
}


def profile_for_disasters(disaster_names: list[str]) -> list[str]:
    """返回多个灾种合并后的关注指标（去重，保持顺序）。

    参数说明：
        disaster_names: 灾种名列表（标准灾种）。
    返回：
        指标 code 列表；未知灾种忽略。
    """
    result: list[str] = []
    seen: set[str] = set()
    for name in disaster_names:
        for code in DISASTER_METRIC_PROFILE.get(name, ()):
            if code not in seen:
                seen.add(code)
                result.append(code)
    return result
