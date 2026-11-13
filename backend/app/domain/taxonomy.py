"""领域层词表：灾种、区域、指标字典与映射规则（零依赖，纯常量与函数）。"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 灾种
# --------------------------------------------------------------------------

# 标准灾种：可独立成灾的灾害类型，构建与问答共用（17 个）。
STANDARD_DISASTER_TYPES: tuple[str, ...] = (
    "强对流", "暴雨", "大暴雨", "强降水", "短时强降水", "雷暴大风", "大风",
    "冰雹", "雨雪", "降雪", "暴雪", "寒潮", "低温", "高温", "沙尘", "霜冻", "雾",
)

# 宽泛灾种词：不是独立灾种，只用于标题匹配与家族成员，避免"降水"被误当灾种。
DISASTER_BROAD_TERMS: tuple[str, ...] = ("降水", "弱降水", "雷暴", "浓雾")

# 灾种家族映射：以标准灾种为键，值为"查询该灾种时应一并纳入的相关灾种集合"。
# 用于匹配相似度计算：查询"暴雨"时，命中"大暴雨/强降水/短时强降水/降水"的过程也算相关。
DISASTER_FAMILY: dict[str, tuple[str, ...]] = {
    "雷暴大风": ("雷暴大风", "雷暴", "大风", "强对流"),
    "短时强降水": ("短时强降水", "强降水", "暴雨"),
    "大暴雨": ("大暴雨", "暴雨", "强降水"),
    "暴雨": ("暴雨", "大暴雨", "强降水", "短时强降水", "降水", "弱降水"),
    "强降水": ("强降水", "短时强降水", "暴雨", "大暴雨", "降水"),
    "强对流": ("强对流", "雷暴", "大风", "冰雹", "短时强降水", "雷暴大风"),
    "大风": ("大风", "雷暴大风", "强对流"),
    "冰雹": ("冰雹", "强对流", "雷暴大风"),
    "雨雪": ("雨雪", "降雪", "暴雪"),
    "降雪": ("降雪", "雨雪", "暴雪"),
    "暴雪": ("暴雪", "降雪", "雨雪"),
    "寒潮": ("寒潮", "低温", "霜冻", "大风"),
    "低温": ("低温", "寒潮", "霜冻"),
    "霜冻": ("霜冻", "低温", "寒潮"),
    "高温": ("高温",),
    "沙尘": ("沙尘",),
    "雾": ("雾", "浓雾"),
}

# 标题词表：标题匹配时允许出现宽泛词（"降水""雷暴"等），去重保序。
TITLE_DISASTER_TERMS: tuple[str, ...] = tuple(dict.fromkeys(
    [*STANDARD_DISASTER_TYPES, *DISASTER_BROAD_TERMS,
     *(member for family in DISASTER_FAMILY.values() for member in family)]
))


def expand_disaster_family(code: str) -> tuple[str, ...]:
    """展开灾种家族：返回查询灾种 code 的家族成员（含自身）。

    参数说明：
        code: 标准灾种名，如 "暴雨"。
    返回：
        家族成员元组；未知灾种返回 (code,) 自身。
    """
    return DISASTER_FAMILY.get(code, (code,))


def is_standard_disaster(code: str) -> bool:
    """判断灾种名是否为标准灾种。

    参数说明：
        code: 灾种名。
    返回：
        是标准灾种返回 True，宽泛词/未知词返回 False。
    """
    return code in STANDARD_DISASTER_TYPES


# --------------------------------------------------------------------------
# 区域
# --------------------------------------------------------------------------

# 山西省 11 个地级市（城市级别，区域展开与全省覆盖判断以此为准）。
SHANXI_CITIES: tuple[str, ...] = (
    "太原", "大同", "朔州", "忻州", "阳泉", "晋中", "吕梁",
    "长治", "晋城", "临汾", "运城",
)

# 大范围区域别名 → 展开为地级市列表。
# 注意：与"晋中市"（城市）区分，"山西中部"（区域）展开为 4 市。
AREA_ALIASES: dict[str, tuple[str, ...]] = {
    "晋北": ("大同", "朔州", "忻州"),
    "山西北部": ("大同", "朔州", "忻州"),
    "北部": ("大同", "朔州", "忻州"),
    "山西中部": ("太原", "阳泉", "晋中", "吕梁"),
    "中部": ("太原", "阳泉", "晋中", "吕梁"),
    "晋南": ("长治", "晋城", "临汾", "运城"),
    "山西南部": ("长治", "晋城", "临汾", "运城"),
    "南部": ("长治", "晋城", "临汾", "运城"),
    "山西东部": ("大同", "忻州", "阳泉", "晋中", "长治", "晋城"),
    "东部山区": ("大同", "忻州", "阳泉", "晋中", "长治", "晋城"),
    "太行山区": ("大同", "忻州", "阳泉", "晋中", "长治", "晋城"),
    "东部": ("大同", "忻州", "阳泉", "晋中", "长治", "晋城"),
    "山西西部": ("朔州", "忻州", "吕梁", "临汾", "运城"),
    "西部山区": ("朔州", "忻州", "吕梁", "临汾", "运城"),
    "吕梁山区": ("忻州", "吕梁", "临汾"),
    "西部": ("朔州", "忻州", "吕梁", "临汾", "运城"),
    "东北部": ("大同", "忻州", "阳泉"),
    "西北部": ("大同", "朔州", "忻州", "吕梁"),
    "东南部": ("长治", "晋城"),
    "西南部": ("临汾", "运城"),
}

# 全省/山西省 别名 → 11 市全量。
PROVINCE_ALIASES: tuple[str, ...] = ("全省", "山西省", "山西全省", "山西")


def expand_area(name: str) -> tuple[str, ...]:
    """把区域别名或城市名展开为地级市列表。

    参数说明：
        name: 区域别名（晋北/山西中部…）或城市名（太原…）。
    返回：
        地市元组；城市名返回自身；全省别名返回 11 市；未知返回空元组。
    """
    if name in PROVINCE_ALIASES:
        return SHANXI_CITIES
    if name in AREA_ALIASES:
        return AREA_ALIASES[name]
    if name in SHANXI_CITIES:
        return (name,)
    return ()


def scan_regions(text: str) -> list[tuple[str, str]]:
    """扫描文本中的区域表述，按最长匹配优先返回 (名称, 类型)。

    参数说明：
        text: 待扫描文本（标题/正文）。
    返回：
        [(区域名, 类型)]，类型为 province（全省）/ area（大区域）/ city（地市）。
        同一名称去重，保持出现顺序。
    """
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    candidates = [*PROVINCE_ALIASES, *sorted(AREA_ALIASES, key=len, reverse=True), *SHANXI_CITIES]
    for name in candidates:
        if name in text and name not in seen:
            if name in PROVINCE_ALIASES:
                kind = "province"
            elif name in AREA_ALIASES:
                kind = "area"
            else:
                kind = "city"
            found.append((name, kind))
            seen.add(name)
    return found


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------

# 指标定义：code -> (名称, 类别, 单位, 值形态)
# 值形态：value 单值 / range 区间 / scale 等级 / stat 阈值统计
METRIC_DEFINITIONS: dict[str, tuple[str, str, str, str]] = {
    # 降水
    "precipitation_total_range": ("降水量范围", "降水", "mm", "range"),
    "precipitation_total_max": ("过程最大降水量", "降水", "mm", "value"),
    "precipitation_avg": ("平均降水量", "降水", "mm", "value"),
    "precipitation_anomaly": ("降水距平", "降水", "mm", "value"),
    "hourly_max_rain_intensity": ("最大小时雨强", "降水", "mm/h", "value"),
    "rainstorm_station_count": ("暴雨站数", "降水", "站", "value"),
    "heavy_rainstorm_station_count": ("大暴雨站数", "降水", "站", "value"),
    "short_duration_heavy_rain_hours": ("短强时次", "降水", "个", "value"),
    "precipitation_county_count": ("降水县数", "降水", "个", "value"),
    # 风
    "wind_gust_max_speed": ("极大风速", "风", "m/s", "value"),
    "wind_gust_max_scale": ("极大风速等级", "风", "级", "scale"),
    "wind_max_speed": ("最大风速", "风", "m/s", "value"),
    "wind_speed_ge_threshold_count": ("达到某阈值风力站数", "风", "站", "stat"),
    "wind_scale_distribution": ("风力等级分布", "风", "站", "stat"),
    # 降温
    "temp_drop_total_range": ("过程降温幅度范围", "降温", "℃", "range"),
    "temp_drop_max": ("最大降温幅度", "降温", "℃", "value"),
    "temp_drop_24h_max": ("24h 最大降温", "降温", "℃", "value"),
    "temp_drop_8_12_count": ("降温 8~12℃ 站数", "降温", "站", "value"),
    # 低温
    "temp_min": ("最低气温", "低温", "℃", "value"),
    "temp_below_0_count": ("0℃ 以下县数", "低温", "个", "value"),
    "temp_below_neg20_count": ("-20℃ 以下县数", "低温", "个", "value"),
    # 高温
    "temp_max": ("最高气温", "高温", "℃", "value"),
    "temp_ge_35_count": ("≥35℃ 县数", "高温", "个", "value"),
    "temp_37_40_count": ("37~40℃ 县数", "高温", "个", "value"),
    # 积雪
    "snow_depth_max": ("最大积雪深度", "积雪", "cm", "value"),
    "snow_depth_range": ("积雪深度范围", "积雪", "cm", "range"),
    "snow_ge_5_count": ("积雪 ≥5cm 站数", "积雪", "站", "value"),
    # 能见度
    "visibility_min": ("最低能见度", "能见度", "km", "value"),
    # 强对流环境
    "cape_max": ("CAPE 最大值", "强对流环境", "J/kg", "value"),
    "k_index_max": ("K 指数", "强对流环境", "℃", "value"),
    "bli_min": ("BLI 最小值", "强对流环境", "", "value"),
    "wind_shear_0_6km": ("0-6km 垂直风切变", "强对流环境", "m/s", "value"),
    "t85": ("T85 温度", "强对流环境", "℃", "value"),
    "h_neg20": ("-20℃ 高度", "强对流环境", "km", "value"),
    "wbz": ("湿球零度层高度", "强对流环境", "km", "value"),
    "dcape_max": ("DCAPE", "强对流环境", "J/kg", "value"),
    "si_index": ("SI 指数", "强对流环境", "", "value"),
    "tt_index": ("TT 指数", "强对流环境", "", "value"),
    # 天气实况
    "wind_county_ge_5": ("5 级以上大风县市数", "天气实况", "个", "value"),
}

# 指标类别（用于指标检索与画像分组）。
METRIC_CATEGORIES: tuple[str, ...] = (
    "降水", "风", "降温", "低温", "高温", "积雪", "能见度", "强对流环境", "天气实况",
)


def find_metric_by_name(name: str) -> str | None:
    """按指标中文名反查指标 code。

    参数说明：
        name: 指标中文名，如 "极大风速"。
    返回：
        指标 code；未命中返回 None。
    """
    for code, (metric_name, _category, _unit, _vtype) in METRIC_DEFINITIONS.items():
        if metric_name == name:
            return code
    return None


# --------------------------------------------------------------------------
# 图件
# --------------------------------------------------------------------------

# 图件类型（沿用旧系统 8 类）。
IMAGE_TYPES: tuple[str, ...] = (
    "radar", "satellite", "precipitation", "wind",
    "sounding", "synoptic", "temperature", "warning",
)

def region_names_for_match(name: str) -> tuple[str, ...]:
    """展开区域查询词，使城市查询也能命中大区域标签。

    参数说明：
        name: 用户问题中的城市、区域别名或全省表述。
    返回：
        可直接用于 PostgreSQL 区域名称匹配的去重名称；未知名称返回自身。
    """
    if name in PROVINCE_ALIASES or name == "山西":
        # 全省查询需同时命中：全省别名 + 11 市 + 全部大区域标签（晋北/晋南等），
        # 否则只按区域标注的个例（如 7 月 7-9 日暴雨仅标"晋北/晋南"）会被漏掉。
        return tuple(dict.fromkeys((*PROVINCE_ALIASES, "山西", *SHANXI_CITIES, *AREA_ALIASES)))

    if name in SHANXI_CITIES:
        member_groups = [members for members in AREA_ALIASES.values() if name in members]
        aliases = [
            alias
            for alias, members in AREA_ALIASES.items()
            if members in member_groups
        ]
        return tuple(dict.fromkeys((name, *aliases)))

    members = AREA_ALIASES.get(name)
    if members is not None:
        aliases = [
            alias for alias, value in AREA_ALIASES.items() if value == members
        ]
        return tuple(dict.fromkeys((*aliases, *members)))

    return (name,)
