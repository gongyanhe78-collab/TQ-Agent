# 2026-11-10 数据架构与存储详细设计（重建版）

> 分支：`codex/rebuild`　功能参照基准：`codex/evaluation-optimization`（最新版）
> 数据源：`resource/` 下 7 份 2025 年月度天气过程总结 PDF
> 存储选型：PostgreSQL（结构化事实）+ Milvus（向量）+ 对象存储（S3 兼容，图件/快照；本地 SeaweedFS，生产 MinIO / 云 OSS）
> 本文档为详细设计，所有表结构、枚举、映射均为落地依据。

---

## 1. 概述

### 1.1 背景

旧系统以 24 个 JSON 个例 + 本地文件目录作为数据底座，存在以下问题：

1. 个例为手工整理的 JSON 快照，与 PDF 原文脱节，无法追溯、无法增量更新；
2. 向量索引、图件、元数据散落在 `data/` 目录，无统一存储与一致性保障；
3. 灾种/区域靠硬编码枚举，查询匹配时用"字符串包含"兜底，扩展性差；
4. 指标（最大风速、降水等级等）无结构化存储，问答时依赖运行时抽取，慢且不稳定。

本次重建改为：**构建时从 PDF 预计算解析 → 结构化入库 → 向量入库 → 图件入库**，
运行时全部走存储检索，不再做临时抽取。

### 1.2 设计目标

- 指标有确切数字的（最大风速、风力等级、降水量、降温幅度、高温温度等）全部结构化入库，可被 SQL 过滤、可被问答引用；
- 灾种支持**家族映射**，一个过程可对应**多个灾种**；
- 预警与个例**显式关联**，支持一对多、多对多；
- 区域支持**别名映射**（晋北→大同朔州忻州等），并解决"晋中=城市 / 山西中部=区域"的语义冲突；
- PostgreSQL / Milvus / 对象存储 三者以 `case_id` 为统一主键串联，构建期与运行期数据流清晰。

---

## 2. 数据源分析（resource/ 7 份 PDF）

### 2.1 个例（天气过程）清单

从 7 份 PDF 共提取 **24 个天气过程**：

| 月份 | 过程 | 标题中的灾种 |
|---|---|---|
| 1 月 | 1 月 11 日降雪 | 降雪 |
| 1 月 | 1 月 14-15 日寒潮 | 寒潮 |
| 1 月 | 1 月 23-26 日雨雪寒潮大风 | 雨雪、寒潮、大风 |
| 2 月 | 2 月 5-8 日寒潮大风 | 寒潮、大风 |
| 2 月 | 2 月 19-22 日雨雪 | 雨雪 |
| 3 月 | 3 月 1-3 日雨雪 | 雨雪 |
| 3 月 | 3 月 14-15 日暴雪 | 暴雪 |
| 3 月 | 3 月 25-28 日沙尘、寒潮、雨雪 | 沙尘、寒潮、雨雪 |
| 4 月 | 4 月 11-13 日极端大风和寒潮、沙尘、霜冻、弱降水 | 大风、寒潮、沙尘、霜冻、降水 |
| 4 月 | 4 月 16-18 日大风、沙尘、霜冻和降水 | 大风、沙尘、霜冻、降水 |
| 4 月 | 4 月 20-21 日降水大风 | 降水、大风 |
| 5 月 | 5 月 2 日雷暴大风 | 雷暴大风 |
| 5 月 | 5 月 8-9 日强对流 | 强对流 |
| 5 月 | 5 月 16 日大风 | 大风 |
| 5 月 | 5 月 19-21 日高温 | 高温 |
| 5 月 | 5 月 21-22 日暴雨 | 暴雨 |
| 6 月 | 6 月 13-14 日大范围降水 | 降水 |
| 6 月 | 6 月 27-28 日强对流 | 强对流 |
| 7 月 | 7 月 2-3 日分散性暴雨 | 暴雨 |
| 7 月 | 7 月 7-9 日暴雨 | 暴雨 |
| 7 月 | 7 月 23-26 日北部暴雨 | 暴雨 |
| 7 月 | 7 月 28 日强对流 | 强对流 |
| 7 月 | 7 月 12-18 日持续性高温 | 高温 |
| 7 月 | 7 月 28-31 日高温 | 高温 |

> 注意：7 月过程顺序在 PDF 中为 2-3、7-9、23-26、28 强对流、12-18 高温、28-31 高温，实际按时间排序如上表（7 月 12-18 高温在正文中位于 28 日强对流之后，但时间早于 28 日）。

### 2.2 指标清单（有确切数字的指标）

按类别整理 PDF 中真实出现的、**带数字**的指标：

#### 降水类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 降水量范围 | mm | 0.1～23.5（繁峙～永济） |
| 过程最大降水量 | mm | 23.4（永济） |
| 全省平均降水量 | mm | 7.3（较常年偏多 3.5mm，92.1%） |
| 最大小时雨强 | mm/h | 36.8、67.8 |
| 暴雨站数 | 站 | 92 站 |
| 大暴雨站数 | 站 | 9 站 |
| 短时强降水时次 | 个 | 3 个 |
| 降水县（市、区）数 | 个 | 30 个、51 个、117 个 |

#### 风类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 极大风速 | m/s | 39.7、37.4、29.9、23.3、17 |
| 极大风速风力等级 | 级 | 13 级、11 级、8 级 |
| 最大风速 | m/s | 23.3（交口）、24.7（阳泉矿区） |
| ≥某风力等级站（县）数 | 站 | 5 级以上 116 县市、6 级以上 103 县市、7 级以上 41 县市 |
| ≥17.2m/s（8 级）站数 | 站 | 116 站 |
| 风力等级分布 | 站 | 8 级、10 级、11 级、13 级站数分布 |

#### 降温类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 过程降温幅度范围 | ℃ | 1.9～12.7、0.9～15.4（五寨） |
| 最大降温幅度 | ℃ | 15.4（五寨）、12.7（汾阳） |
| 24h 最大降温 | ℃ | 12.7 |
| 降温 8~12℃ 站数 | 站 | 37 站 |
| 降温 ≥10℃ 站数 | 站 | 13 站、2 站 |

#### 低温类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 最低气温 | ℃ | -30.4（右玉）、-29.8、-25.6、-30.7 |
| 0℃ 以下县（市、区）数 | 个 | 117 |
| -20℃ 以下县（市、区）数 | 个 | 8、16 |
| -20～-10℃ 县（市、区）数 | 个 | 86、65 |

#### 高温类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 最高气温 | ℃ | 40.7（阳泉矿区）、41.7、41.5（霍州） |
| ≥35℃ 县（市、区）数 | 个 | 80、97、70 |
| 37~40℃ 区县数 | 个 | 若干（正文分段统计） |

#### 积雪类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 最大积雪深度 | cm | 10（平陆）、21（神池） |
| 积雪深度范围 | cm | 1-5、1-4、1-21 |
| 积雪 ≥5cm 站数 | 站 | 8 站、38 站 |

#### 能见度/沙尘类
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 最低能见度 | km | 0.6、1.3、2.86、0.96 |

#### 强对流环境类（探空/指数）
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| CAPE | J/kg | 1901.8、1690.1、757.4、1.2 |
| K 指数 | ℃ | 46.5、41.2、30 |
| BLI | 无 | -5、-3.6、2 |
| 0-6km 垂直风切变 | m/s | 18.2、20.7 |
| T85 | ℃ | 25~32.8、30 |
| -20℃ 高度 | km | 5.4 |
| 湿球零度层高度（WBZ） | km | 3.1 |
| DCAPE | J/kg | 923 |
| SI 指数 / TT 指数 | 无 | 3 / 正文提及 |

#### 天气实况类（带数字的统计）
| 指标 | 单位 | PDF 真实样例 |
|---|---|---|
| 5 级以上大风县市数 | 个 | 116 县市 |
| 降水站点/县数 | 个 | 全省 117 县（市、区） |

> 以上全部来自 7 份 PDF 的实际文本扫描（`.tmp/metrics_scan.txt` 有 533 行扫描记录），是指标字典的真实依据。

### 2.3 灾种清单

PDF 正文/标题覆盖的灾害关键词：

降雪、寒潮、大风、雨雪、暴雪、沙尘、霜冻、弱降水、雷暴大风、强对流、高温、暴雨、大暴雨、短时强降水、冰雹、浓雾/雾、降水。

其中"弱降水""降水""浓雾"是宽泛描述词，不作为独立标准灾种，归入对应家族。

### 2.4 预警数据形态

每份月度报告都有「预报服务情况」/「预警服务情况」章节，形态分两种：

1. **过程中预警描述**：如"针对此次降水过程……共发布暴雨蓝色预警 5 期、暴雨黄色预警 2 期、高温黄色预警 2 期、雷暴大风蓝色预警 1 期、雷暴大风黄色预警 2 期"——可显式关联到该过程；
2. **月度预警总表**：报告末尾按"时间 | 种类 | 内容"列出当月全部预警（如 5 月 27 期、7 月 38 期），字段包括：
   - 发布时间（精确到时分，如"05 月 02 日 10 时 10 分"）
   - 种类（如 霜冻蓝色预警、大风蓝色预警、暴雨黄色预警、高温橙色预警、雷暴大风蓝色预警、沙尘蓝色预警）
   - 状态标记（变更、降级发布、解除）
   - 预警区域（如"大同市、朔州市、忻州市、吕梁市北部、太原市西部"）
   - 预警内容（如"预计未来 24 小时预警区域可能受大风影响，平均风力可达 6 级以上，或者阵风 7 级以上"）

真实预警种类枚举：大风（蓝/黄/橙）、寒潮（蓝/黄）、霜冻（蓝）、沙尘（蓝）、暴雨（蓝/黄）、高温（黄/橙）、雷暴大风（蓝/黄）。

---

## 3. 灾种体系设计

### 3.1 标准灾种枚举

沿用旧系统并覆盖 PDF 实际，标准灾种 **17 个**：

强对流、暴雨、大暴雨、强降水、短时强降水、雷暴大风、大风、冰雹、雨雪、降雪、暴雪、寒潮、低温、高温、沙尘、霜冻、雾

### 3.2 灾种家族映射表

以"标准灾种为 key、值为相关集合"的方式建模（与旧系统 DISASTER_FAMILY 一致，便于匹配时做家族相似度计算）：

| 标准灾种 | 家族成员（含自身） | 说明 |
|---|---|---|
| 雷暴大风 | 雷暴大风、雷暴、大风、强对流 | 雷暴为宽泛词 |
| 短时强降水 | 短时强降水、强降水、暴雨 | |
| 大暴雨 | 大暴雨、暴雨、强降水 | |
| 暴雨 | 暴雨、大暴雨、强降水、短时强降水、降水、弱降水 | 弱降水/降水为宽泛词 |
| 强降水 | 强降水、短时强降水、暴雨、大暴雨、降水 | |
| 强对流 | 强对流、雷暴、大风、冰雹、短时强降水、雷暴大风 | 覆盖 5 月 8-9 日、6 月 27-28 日、7 月 28 日过程 |
| 大风 | 大风、雷暴大风、强对流 | 4 月极端大风过程 |
| 冰雹 | 冰雹、强对流、雷暴大风 | |
| 雨雪 | 雨雪、降雪、暴雪 | |
| 降雪 | 降雪、雨雪、暴雪 | |
| 暴雪 | 暴雪、降雪、雨雪 | |
| 寒潮 | 寒潮、低温、霜冻、大风 | 寒潮常伴大风 |
| 低温 | 低温、寒潮、霜冻 | |
| 霜冻 | 霜冻、低温、寒潮 | |
| 高温 | 高温 | 独立 |
| 沙尘 | 沙尘 | 独立（与雾不合并，能见度指标共用但灾种分开） |
| 雾 | 雾、浓雾 | 浓雾为宽泛词 |

设计要点：

1. **家族是"查询展开"用的**：查询灾种 A 时，把 family(A) 展开，与个例的灾种标签集合做相似度计算，而不是精确等于；
2. **宽泛词不进标准枚举**：降水、弱降水、雷暴、浓雾只出现在家族成员和标题词表，避免"降水"被误当成独立灾种；
3. **寒潮族含大风**：PDF 中寒潮过程基本都伴随大风（1 月 14-15 日、2 月 5-8 日），加进去能提高召回；
4. **雾与沙尘分开**：虽然都影响能见度，但灾害属性、预警种类完全不同，不合并家族。

### 3.3 多灾种个例处理

一个过程对应多个灾种（如"1 月 23-26 日雨雪寒潮大风"）是常态，采用**多对多关联 + 主灾种**方案：

- `case_disaster` 关联表记录一个过程的所有灾种，`is_primary` 标记主灾种；
- 主灾种判定规则：
  1. 标题中第一个出现的灾种词（如"雨雪寒潮大风"→ 雨雪）；
  2. 标题无灾种词时，取正文出现频次最高的灾种；
  3. 兜底为"降水/强对流"等宽泛类。
- 匹配语义：
  - 查询灾种与个例灾种集合直接命中 → 强匹配（1.0）；
  - 查询灾种命中个例**主灾种的家族** → 高置信（0.85）；
  - 查询灾种命中个例**次要灾种的家族** → 中置信（0.6）；
  - 仅家族成员命中 → 弱置信（0.35）。
- 展示时：主灾种作为个例标签首位，次要灾种按序排列。

### 3.4 灾种画像与指标关联

每个标准灾种绑定一组"关注指标"（用于问答聚焦与画像）：

| 灾种 | 关注指标 |
|---|---|
| 暴雨/大暴雨/强降水/短时强降水 | 降水量、最大小时雨强、暴雨站数、短强时次 |
| 大风/雷暴大风 | 极大风速、风力等级、≥阈值站数 |
| 寒潮/低温/霜冻 | 降温幅度、最低气温、24h 降温 |
| 高温 | 最高气温、≥35℃ 县数 |
| 降雪/雨雪/暴雪 | 降水量、积雪深度 |
| 沙尘/雾 | 最低能见度 |
| 强对流 | CAPE、K 指数、0-6km 风切变、冰雹 |

---

## 4. 区域体系设计

### 4.1 山西省 11 地市（标准城市枚举）

太原、大同、朔州、忻州、阳泉、晋中、吕梁、长治、晋城、临汾、运城

### 4.2 区域别名映射表

以"区域别名 → 展开为地市列表"建模（沿用旧系统 query_taxonomy 并补全）：

| 别名（含同义词） | 展开为地市 | 说明 |
|---|---|---|
| 晋北 / 山西北部 / 北部 | 大同、朔州、忻州 | 用户问的"晋北" |
| 山西中部 / 中部 | 太原、阳泉、晋中、吕梁 | 用户问的"山西中部" |
| 晋南 / 山西南部 / 南部 | 长治、晋城、临汾、运城 | |
| 山西东部 / 东部 / 东部山区 / 太行山区 | 大同、忻州、阳泉、晋中、长治、晋城 | |
| 山西西部 / 西部 / 西部山区 | 朔州、忻州、吕梁、临汾、运城 | |
| 吕梁山区 | 忻州、吕梁、临汾 | |
| 东北部 | 大同、忻州、阳泉 | |
| 西北部 | 大同、朔州、忻州、吕梁 | |
| 东南部 | 长治、晋城 | |
| 西南部 | 临汾、运城 | |
| 全省 / 山西省 | 11 市全量 | |

用户问题的直接回答：

- **晋中** = 一个地级市（太原/阳泉/晋中/吕梁中的"晋中"），本身下辖 11 个县（市、区）；
- **晋北** = 大同、朔州、忻州；
- **山西中部** = 太原、阳泉、晋中、吕梁。

### 4.3 语义冲突与解析优先级

关键冲突：**"晋中"既是地市，又是"山西中部"的简称**。

解决规则：

1. 精确别名优先：`晋中` 命中 city 类型（晋中市），不会误展开为 4 市；
2. 区域方向词用全称：`山西中部`、`中部` 命中 area 类型，展开为 4 市；
3. 最长匹配优先：同一句里同时出现"中部"和"山西中部"时，先匹配更长的"山西中部"；
4. 若文本是"晋中北部/晋中局部/晋中西部"这类**带方位后缀**的表述，解析为"晋中市 + 方位限定"，在 `case_region.scope` 或 `source_text` 中保留原话，不强行展开。

### 4.4 区域落库

- `region` 表存两类：city（11 市）与 area（20 个区域）；
- `region_alias` 表存所有别名（含"北部/山西北部/晋北"→ 同一 region_id）；
- `case_region` 关联个例与区域，`scope=whole`（全省）或 `partial`（部分），保留 `source_text` 原文。

---

## 5. 指标模型设计

### 5.1 设计原则

1. **通用指标字典 + 值表**，不按灾种写死字段——因为不同过程指标差异大，且未来新增 PDF 指标无需改表；
2. 每个指标值支持 4 种形态：**单值 / 区间 / 等级 / 阈值统计**，覆盖 PDF 中"介于 0.1～23.5 之间""达到 8 级""共 116 县市出现 5 级以上大风"三类句式；
3. 保留 `source_text` 原文，保证可追溯、可回显；
4. **构建时预计算入库**，运行时不抽取。

### 5.2 指标字典（metric_definition 初始数据）

| code | 名称 | 类别 | 单位 | 值形态 |
|---|---|---|---|---|
| precipitation_total_range | 降水量范围 | 降水 | mm | range |
| precipitation_total_max | 过程最大降水量 | 降水 | mm | value |
| precipitation_avg | 平均降水量 | 降水 | mm | value |
| precipitation_anomaly | 降水距平 | 降水 | mm / % | value |
| hourly_max_rain_intensity | 最大小时雨强 | 降水 | mm/h | value |
| rainstorm_station_count | 暴雨站数 | 降水 | 站 | value |
| heavy_rainstorm_station_count | 大暴雨站数 | 降水 | 站 | value |
| short_duration_heavy_rain_hours | 短强时次 | 降水 | 个 | value |
| precipitation_county_count | 降水县数 | 降水 | 个 | value |
| wind_gust_max_speed | 极大风速 | 风 | m/s | value |
| wind_gust_max_scale | 极大风速等级 | 风 | 级 | scale |
| wind_max_speed | 最大风速 | 风 | m/s | value |
| wind_speed_ge_threshold_count | 达到某阈值风力站数 | 风 | 站 | stat |
| wind_scale_distribution | 风力等级分布 | 风 | 站 | stat |
| temp_drop_total_range | 过程降温幅度范围 | 降温 | ℃ | range |
| temp_drop_max | 最大降温幅度 | 降温 | ℃ | value |
| temp_drop_24h_max | 24h 最大降温 | 降温 | ℃ | value |
| temp_drop_8_12_count | 降温 8~12℃ 站数 | 降温 | 站 | value |
| temp_min | 最低气温 | 低温 | ℃ | value |
| temp_below_0_count | 0℃ 以下县数 | 低温 | 个 | value |
| temp_below_neg20_count | -20℃ 以下县数 | 低温 | 个 | value |
| temp_max | 最高气温 | 高温 | ℃ | value |
| temp_ge_35_count | ≥35℃ 县数 | 高温 | 个 | value |
| temp_37_40_count | 37~40℃ 县数 | 高温 | 个 | value |
| snow_depth_max | 最大积雪深度 | 积雪 | cm | value |
| snow_depth_range | 积雪深度范围 | 积雪 | cm | range |
| snow_ge_5_count | 积雪 ≥5cm 站数 | 积雪 | 站 | value |
| visibility_min | 最低能见度 | 能见度 | km | value |
| cape_max | CAPE 最大值 | 强对流环境 | J/kg | value |
| k_index_max | K 指数 | 强对流环境 | ℃ | value |
| bli_min | BLI 最小值 | 强对流环境 | 无 | value |
| wind_shear_0_6km | 0-6km 垂直风切变 | 强对流环境 | m/s | value |
| t85 | T85 温度 | 强对流环境 | ℃ | value |
| h_neg20 | -20℃ 高度 | 强对流环境 | km | value |
| wbz | 湿球零度层高度 | 强对流环境 | km | value |
| dcape_max | DCAPE | 强对流环境 | J/kg | value |
| si_index | SI 指数 | 强对流环境 | 无 | value |
| tt_index | TT 指数 | 强对流环境 | 无 | value |
| wind_county_ge_5 | 5 级以上大风县市数 | 天气实况 | 个 | value |

### 5.3 PG 表结构（指标部分）

```sql
-- 指标定义表
CREATE TABLE metric_definition (
    metric_id   SMALLSERIAL PRIMARY KEY,
    code        VARCHAR(64)  UNIQUE NOT NULL,   -- wind_gust_max_speed
    name        VARCHAR(64)  NOT NULL,          -- 极大风速
    category    VARCHAR(32)  NOT NULL,          -- 降水/风/降温/低温/高温/积雪/能见度/强对流环境/天气实况
    unit        VARCHAR(16),                    -- m/s、mm、℃、km、J/kg、级
    value_type  VARCHAR(16)  NOT NULL,          -- value / range / scale / stat
    description VARCHAR(255)
);

-- 个例指标值表（一条个例一个指标可有多条：多日、多站点）
CREATE TABLE case_metric_value (
    id           BIGSERIAL PRIMARY KEY,
    case_id      UUID REFERENCES case_record(case_id),
    metric_id    SMALLINT REFERENCES metric_definition(metric_id),
    value        NUMERIC,                       -- 单值；或区间形态时的代表值
    min_value    NUMERIC,                       -- 区间下限
    max_value    NUMERIC,                       -- 区间上限
    scale        VARCHAR(16),                   -- 等级：13 级、8 级
    threshold    NUMERIC,                       -- 统计阈值：17.2（m/s）、5（级）
    stat_count   INTEGER,                       -- 满足阈值的站/县数
    location     VARCHAR(64),                   -- 极值站点/区域：右玉、天镇
    occurred_on  DATE,                          -- 日期/时段
    stat_scope   VARCHAR(32),                   -- 全省 / XX 地区
    source_text  TEXT                           -- 原文，用于追溯与回显
);

CREATE INDEX idx_cm_case ON case_metric_value (case_id);
CREATE INDEX idx_cm_metric ON case_metric_value (metric_id);
```

### 5.4 解析与预计算流程

构建器（builder）中按顺序执行：

1. PDF 文本抽取（pypdf/pdfplumber）；
2. 定位过程章节边界，按过程切分文本；
3. 用**规则解析 + LLM 辅助抽取**生成指标候选（正则匹配单位模式：`(\d+\.?\d*)\s*(mm|m/s|℃|km|cm|J/kg|级)` 等）；
4. 指标候选 → `case_metric_value` 入库，去重键为 `(case_id, metric_id, location, occurred_on)`；
5. 校验：数值合法、单位匹配、范围 min≤max；
6. 人工复核清单：置信度低的候选输出到复核报告。

---

## 6. 预警与个例关联设计

### 6.1 预警数据模型

```sql
CREATE TABLE warning (
    warning_id   UUID PRIMARY KEY,
    issue_time   TIMESTAMP NOT NULL,            -- 发布时间（精确到时分）
    warning_type VARCHAR(32) NOT NULL,          -- 大风/寒潮/暴雨/高温/霜冻/沙尘/雷暴大风
    level        VARCHAR(8)  NOT NULL,          -- 蓝 / 黄 / 橙 / 红
    variant      VARCHAR(32),                   -- 变更 / 降级发布 / 解除 / 空
    area_text    VARCHAR(512),                  -- 预警区域原文
    content      TEXT,                          -- 预警内容
    source_pdf   VARCHAR(255),
    month_report VARCHAR(32),                   -- 所属月度报告：2025-05
    is_attached  BOOLEAN DEFAULT FALSE          -- 是否已关联到个例
);

CREATE INDEX idx_warning_time ON warning (issue_time);
```

### 6.2 关联策略（预警 ↔ 个例）

采用**三级关联**，全部落到 `case_warning` 关联表，带 `relation` 类型与 `confidence`：

1. **显式关联（explicit，置信度 0.95）**
   - 来源：过程章节内"针对此次过程……发布××预警 N 期"的描述；
   - 做法：把该描述中提到的预警（按月表按种类+时间定位）直接 attach 到该过程；
   - 一个过程可挂多条预警，一条预警也可挂多个过程（如 7 月 23-26 日暴雨与 7 月 28 日强对流共用一批预警）。

2. **时间窗关联（temporal，置信度 0.75）**
   - 来源：月度预警总表；
   - 做法：预警发布时间落入 `[start_date - 1天, end_date + 1天]` 窗口的，自动关联到该过程；
   - 同一天/相邻过程有重叠时，关联到**时间最近的**过程，并在复核报告中列出歧义项。

3. **月度兜底（monthly，置信度 0.4）**
   - 窗口外或跨月（如月底发布、下月初解除）的预警，关联到 `month_report`；
   - 若当月只有一个过程，直接关联；否则只挂到月度报告，不强行绑定具体个例，避免错误关联。

4. **人工复核**
   - 构建完成后生成"预警关联复核清单"（未关联预警 + 低置信关联），由业务人员确认后固化。

### 6.3 关联表

```sql
CREATE TABLE case_warning (
    case_id     UUID REFERENCES case_record(case_id),
    warning_id  UUID REFERENCES warning(warning_id),
    relation    VARCHAR(16) NOT NULL,           -- explicit / temporal / monthly
    confidence  NUMERIC(3,2),
    PRIMARY KEY (case_id, warning_id)
);
```

---

## 7. 三存储架构设计（PG + Milvus + 对象存储）

### 7.1 职责划分总览

| 存储 | 职责 | 存什么 |
|---|---|---|
| PostgreSQL | 结构化事实库（唯一权威） | 个例、灾种/区域/指标、预警、文本分块、图件元数据、快照记录、构建任务状态 |
| Milvus | 向量检索 | 个例级语义向量、文本块级语义向量 |
| 对象存储（S3 兼容：SeaweedFS/MinIO/云 OSS） | 对象存储 | 图件（雷达/卫星/降水图等）、快照/导出文件 |
| Redis（可选） | 缓存/会话 | 问答会话、检索结果缓存 |

### 7.2 PostgreSQL Schema（完整）

```sql
-- 个例主表
CREATE TABLE case_record (
    case_id          UUID PRIMARY KEY,
    case_code        VARCHAR(32) UNIQUE NOT NULL,   -- 2025-01-01
    title            VARCHAR(255) NOT NULL,
    source_pdf       VARCHAR(255),
    source_pages     VARCHAR(64),
    year             SMALLINT,
    months           SMALLINT[],
    start_date       DATE,
    end_date         DATE,
    summary          TEXT,                          -- 向量化来源 1
    weather_facts    TEXT,                          -- 向量化来源 2
    forecast_focus   TEXT,
    circulation_desc TEXT,
    intensity_desc   TEXT,
    confidence       NUMERIC(3,2),
    created_at       TIMESTAMPTZ DEFAULT now(),
    updated_at       TIMESTAMPTZ DEFAULT now()
);

-- 灾种（见第 3 章）
CREATE TABLE disaster_type (
    disaster_id SMALLSERIAL PRIMARY KEY,
    code        VARCHAR(32) UNIQUE NOT NULL,
    name        VARCHAR(32) NOT NULL,
    family_group VARCHAR(32),                        -- 家族组名
    is_standard BOOLEAN DEFAULT TRUE
);

CREATE TABLE disaster_family (
    family_id   SMALLSERIAL PRIMARY KEY,
    parent_code VARCHAR(32) NOT NULL,                -- 标准灾种 code
    member_code VARCHAR(32) NOT NULL,                -- 成员 code
    UNIQUE (parent_code, member_code)
);

CREATE TABLE case_disaster (
    case_id     UUID REFERENCES case_record(case_id),
    disaster_id SMALLINT REFERENCES disaster_type(disaster_id),
    is_primary  BOOLEAN DEFAULT FALSE,
    source_text VARCHAR(255),
    PRIMARY KEY (case_id, disaster_id)
);

-- 区域（见第 4 章）
CREATE TABLE region (
    region_id   SMALLSERIAL PRIMARY KEY,
    code        VARCHAR(32) UNIQUE NOT NULL,
    name        VARCHAR(32) NOT NULL,
    region_type VARCHAR(16) NOT NULL,                -- city / area
    parent_code VARCHAR(32)
);

CREATE TABLE region_alias (
    alias_id      SMALLSERIAL PRIMARY KEY,
    alias         VARCHAR(32) UNIQUE NOT NULL,
    region_id     SMALLINT REFERENCES region(region_id),
    canonical_name VARCHAR(32),
    priority      SMALLINT DEFAULT 100               -- 同名冲突时取 priority 小者
);

CREATE TABLE case_region (
    case_id     UUID REFERENCES case_record(case_id),
    region_id   SMALLINT REFERENCES region(region_id),
    scope       VARCHAR(16) DEFAULT 'partial',       -- whole / partial
    source_text VARCHAR(255),
    PRIMARY KEY (case_id, region_id)
);

-- 指标（见第 5 章）
-- metric_definition / case_metric_value 同上

-- 文本分块（向量来源管理）
CREATE TABLE text_chunk (
    chunk_id   UUID PRIMARY KEY,
    case_id    UUID REFERENCES case_record(case_id),
    chunk_type VARCHAR(16) NOT NULL,                 -- summary/weather_facts/circulation/forecast/warning
    title      VARCHAR(255) NOT NULL,                -- 层级标题：过程标题 -> 小节标题（个例定位）
    seq        INTEGER NOT NULL,
    content    TEXT NOT NULL,
    char_count INTEGER,
    UNIQUE (case_id, chunk_type, seq)
);

-- 预警（见第 6 章）
-- 预警（见第 6 章）
-- warning / case_warning 同上

-- 图件元数据（对象存储索引，S3 兼容）
CREATE TABLE image_metadata (
    image_id     UUID PRIMARY KEY,
    case_id      UUID REFERENCES case_record(case_id),
    chunk_id     UUID REFERENCES text_chunk(chunk_id),
    image_type   VARCHAR(32) NOT NULL,               -- radar/satellite/precipitation/wind/sounding/synoptic/temperature/warning
    minio_bucket VARCHAR(64) NOT NULL,
    minio_object VARCHAR(255) NOT NULL,
    caption      VARCHAR(512),
    source_pdf   VARCHAR(255),
    source_page  INTEGER
);

-- 图片-灾种映射（一张图可对应多个灾种，多对多）
CREATE TABLE image_disaster (
    image_id    UUID REFERENCES image_metadata(image_id),
    disaster_id SMALLINT REFERENCES disaster_type(disaster_id),
    PRIMARY KEY (image_id, disaster_id)
);

-- 快照记录
CREATE TABLE snapshot (
    snapshot_id   UUID PRIMARY KEY,
    case_id       UUID REFERENCES case_record(case_id),
    snapshot_type VARCHAR(16) NOT NULL,              -- export / report / answer
    minio_bucket  VARCHAR(64) NOT NULL,
    minio_object  VARCHAR(255) NOT NULL,
    meta          JSONB,
    created_at    TIMESTAMPTZ DEFAULT now()
);

-- 构建任务状态
CREATE TABLE build_task (
    task_id     UUID PRIMARY KEY,
    source_pdf  VARCHAR(255) NOT NULL,
    status      VARCHAR(16) NOT NULL,                -- pending/parsing/pg_done/vector_done/minio_done/done/failed
    case_count  INTEGER,
    error       TEXT,
    started_at  TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);
```

### 7.3 Milvus Collection 设计

两个 collection，职责分离；其中 `chunk_embedding` 采用**稠密 + 稀疏混合索引**（单 collection 双向量字段）。

```yaml
# Collection 1：个例级向量 —— 相似个例匹配 / 画像检索（仅稠密向量）
case_embedding:
  fields:
    - id          (int64, auto_id)
    - case_id     (varchar, 主键引用 PG)
    - content_type(varchar)      # summary / weather_facts
    - embedding   (float_vector, dim=1024 或 1536，随模型定)
    - year        (int64)        # 支持时间过滤
    - disaster_codes (varchar[], 标量数组，可过滤)
    - region_codes   (varchar[], 标量数组，可过滤)
  index: HNSW
  metric: COSINE

# Collection 2：文本块级向量 —— RAG 问答检索（稠密 + 稀疏混合索引）
chunk_embedding:
  fields:
    - id          (int64, auto_id)
    - chunk_id    (varchar, 主键，引用 PG text_chunk)
    - case_id     (varchar)
    - chunk_type  (varchar)      # summary/weather_facts/circulation/forecast/warning
    - title       (varchar)      # 层级标题：过程标题 -> 小节标题（个例定位）
    - text        (varchar, max_length=4096, enable_analyzer=True, analyzer={"type":"chinese"})
    - dense_vector   (float_vector, dim=1024 或 1536，随模型定)
    - sparse_vector  (sparse_float_vector)   # 由 BM25 Function 自动生成
    - seq         (int64)        # 同类型内块序号，与 PG 一致
  indexes:
    - dense_vector:  HNSW, metric=COSINE
    - sparse_vector: SPARSE_INVERTED_INDEX, metric=BM25, params={bm25_k1: 1.2, bm25_b: 0.75}
  functions:
    - text_bm25: BM25(input_field_names=["text"], output_field_names=["sparse_vector"])
```

### 7.3.1 切分策略（按个例切分）

**基本原则：一切分块都以"个例（case）"为边界，不允许跨个例合并文本；每个块必须能定位到自己的个例。**

1. **切分单元**：每个 `ParsedCase` 独立切分，生成自己的 `TextChunk` 列表（领域层 `chunking.py::build_text_chunks()` 已实现，`parsing.py::parse_pdf_text()` 会自动填充 `ParsedCase.chunks`）；
2. **块标题（title）与个例定位**：
   - 每个 chunk 带 **层级标题** `title` = `过程标题 -> 小节标题`，如 `7月28日高温灾害 -> 实况描述`；无小节标题时仅 `过程标题`；
   - 每个 chunk 都带 **个例定位**：`case_id` + `case_code` + `title`（title 内含过程标题），可独立反查属于哪个个例、哪个小节；
   - **例外**：PDF 开头的"天气气候概况/月内天气概况"月度总结不属于任何个例（无 case_id），单独作为 `monthly_summary` 类型块处理或**不入个例检索**，避免污染个例级召回；
3. **分块类型（chunk_type）**：按内容语义分为 5 类 —— `summary`（过程摘要）/ `weather_facts`（天气实况）/ `circulation`（环流形势）/ `forecast`（预报要点）/ `warning`（预警说明）；
4. **块大小与重叠**：
   - 目标块长 **400~600 字**（约 250~400 token），先按**段落**切分（空行/章节自然边界）；
   - 段落超过上限时按**句子**再切；段落小于下限时与相邻段落合并；
   - 同类型相邻块之间**重叠 1 句**（约 30~60 字），避免跨句语义断裂；
5. **序号与唯一性**：同类型内 `seq` 从 1 递增，PG 唯一键 `(case_id, chunk_type, seq)`；
6. **图片与块的对应**：
   - 图片按**所在小节/文本块归属**：`image_metadata.chunk_id` 指向该小节生成的文本块；
   - **图注与图片一一对应**：图注文本存入 `image_metadata.caption`（如 "图1 2025年 4月 11-13日，全国最大阵风分布"），提取时图注必须与对应图片绑定，不允许错位；
   - 图片与灾种的映射存 PG `image_disaster` 表（见 7.2）；
7. **个例级向量**：`case_embedding` 由 `summary` + `weather_facts` 聚合向量（取前 N 字符或平均池化，实现时定），不进 `chunk_embedding`。

> **实现现状（2026-11-10）**：`TextChunk` 已包含 `title`、`case_id`、`case_code`；月度总结目前由 `split_processes()` 过滤，不进入 `ParsedCase.chunks`。如果后续需要让月度总结参与检索，由 builder 单独生成 `monthly_summary` 类型块（无 `case_id`），不要混入个例块。

### 7.3.2 混合索引（dense + sparse）与融合检索

- **稠密向量**：`dense_vector` 用 `DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4` 生成，捕获语义相似；
- **稀疏向量**：用 **Milvus 内置 BM25 Function**（`text_bm25`）从 `text` 字段自动生成，`text` 开启中文分词（`enable_analyzer=True, analyzer_params={"type":"chinese"}`），无需自行训练 SPLADE/BM25；
- **检索融合（HybridSearch + RRF）**：同一查询分别做稠密检索与稀疏检索，再用 **RRF（Reciprocal Rank Fusion）** 融合排序，参数 `dense_top_k / sparse_top_k / rrf_k`（默认 30 / 30 / 60，可在 `.env` 配置）；
- **适用场景**：开放问答（用户口语化提问、专有名词匹配）用混合检索；相似个例匹配用 `case_embedding` 稠密检索即可。

设计要点：

1. **结构化过滤优先**：先按灾种/区域/时间/指标在 PG 过滤出 `case_id` 白名单，再进 Milvus（用 `case_id in [...]` 过滤或先向量召回再 PG 校验），减少无效语义召回；
2. **个例级与块级分离**：相似个例匹配用 case_embedding；开放问答用 chunk_embedding，两者不互相污染；
3. **删除/更新**：重建时按 `case_id` 删除对应实体（Milvus 按过滤条件 delete），保证与 PG 一致；
4. **版本锁定**：Milvus 固定使用 **v2.5.18**（支持 BM25 Function 与 HybridSearch），不使用 3.x 版本；本地出现不兼容/多余的 Milvus 镜像时删除，只保留一个版本。

### 7.4 对象存储 Bucket 设计（S3 兼容）

```yaml
bucket: case-images      # 图件（长期保留）
  object key: {case_code}/{image_type}/{page}_{seq}.png
  例：2025-07-03/radar/p12_01.png

bucket: case-snapshots   # 快照 / 导出（可配生命周期）
  object key: {case_code}/{snapshot_type}/{yyyymmdd_hhmmss}.pdf
  例：2025-07-03/export/20261110_103000.pdf

bucket: build-artifacts  # 构建中间产物（可选，不入库）
```

图件类型枚举（沿用旧系统 8 类）：radar / satellite / precipitation / wind / sounding / synoptic / temperature / warning。

图注与图片对应：提取图片时同步提取图注文本存入 `image_metadata.caption`（如 "图1 2025年 4月 11-13日，全国最大阵风分布"），并按所在小节关联 `chunk_id`；图片与灾种的对应关系存 PG `image_disaster` 表。

> **本地实现说明**：本地对象存储用 **SeaweedFS**（S3 兼容；`minio/minio` 镜像源被禁，SeaweedFS 已实测可拉取并通过 S3 冒烟测试：建桶/上传/读取/预签名 URL 均通过）。生产环境可切换 MinIO 或云 OSS，仅改连接端点，bucket / 对象键 / 预签名 URL 设计不变。

### 7.5 三存储关联设计

统一以 **case_id 为全局主键**，二级关联用 chunk_id / image_id / snapshot_id：

```
PostgreSQL（权威事实）
  case_record.case_id ──┬── case_disaster (灾种)
                       ├── case_region (区域)
                       ├── case_metric_value (指标)
                       ├── case_warning (预警)
                       ├── text_chunk.chunk_id ──→ Milvus chunk_embedding
                       └── image_metadata ──→ 对象存储 case-images/{case_code}/...
                       └── snapshot ──→ 对象存储 case-snapshots/{case_code}/...

Milvus
  case_embedding: case_id + embedding（个例级）
  chunk_embedding: chunk_id + case_id + embedding（块级，chunk_id 反查 PG 原文）

MinIO
  case-images / case-snapshots 的对象键内嵌 case_code，通过 image_metadata / snapshot 表反查 case_id
```

一致性策略：

1. **先 PG 后外存**：先写 PG（拿到 case_id/chunk_id），再写 Milvus/对象存储；任一步失败则 `build_task.status=failed`，可整体重跑该 PDF；
2. **对象键内嵌 case_code**：即使 image_metadata 丢失，也能从对象键反推个例；
3. **幂等重建**：同一 PDF 重建时，先按 `case_code` 清理旧数据（PG 级联删除 + Milvus 按 case_id 删 + 对象存储按前缀删），再全量写入。

### 7.6 构建期数据流（builder）

```
resource/*.pdf
   │ 1. 文本抽取
   ▼
PDF 文本
   │ 2. 过程切分（24 个过程）
   ▼
过程单元（标题/日期/正文/图件位置）
   │ 3. 结构化解析：规则 + LLM 辅助
   ├── 灾种（主/次） → disaster_type / case_disaster
   ├── 区域 → region / region_alias / case_region
   ├── 指标 → metric_definition / case_metric_value
   ├── 预警 → warning / case_warning（三级关联）
   ├── 摘要/实况/环流 → case_record 字段
   ▼
PostgreSQL 写入（先）
   │ 4. 文本分块 + 向量化
   ▼
text_chunk + embedding
   │ 5. 写入 Milvus（次）
   ▼
case_embedding / chunk_embedding
   │ 6. 图件提取上传
   ▼
对象存储 case-images（再次）
   │ 7. 图件元数据入库
   ▼
image_metadata（回写 PG）
   │ 8. 快照（可选）
   ▼
对象存储 case-snapshots + snapshot 表
```

### 7.7 运行期数据流（agents / api）

```
用户问题
   │ 1. 意图解析（query_intent）：灾种/区域/时间/指标
   ▼
结构化条件
   │ 2. PG 结构化过滤 → case_id 白名单
   │    （灾种家族展开 + 区域别名展开 + 时间窗 + 指标阈值）
   ▼
候选个例
   │ 3. Milvus 语义召回（case_embedding / chunk_embedding）
   │    + PG 白名单过滤
   ▼
融合排序（家族相似度 + 时间 + 指标 + 语义分）
   │ 4. 答案组装：引用指标值（PG）、图件（对象存储预签名 URL）、预警（PG）
   ▼
答案 + 证据
```

---

## 8. 实施阶段划分

| 阶段 | 内容 | 产出 |
|---|---|---|
| 1 | 领域层：灾种/区域/指标字典与映射（taxonomy.py、models.py、parsing.py） | 枚举 + 解析工具 |
| 2 | 存储层：PG Schema（Alembic 迁移）、Milvus collection、对象存储 bucket 初始化 | 三存储就绪 |
| 3 | 构建器：PDF → 结构化入库 + 向量入库 + 图件入库 | 24 个过程全量入库 |
| 4 | 检索层：结构化过滤 + 向量召回 + 融合排序 | 可查询的候选检索 |
| 5 | API 与问答 Agent：接入运行时 | 端到端可用 |
| 6 | 评测回归：与 evaluation-optimization 基准对比 | 验收报告 |

## 9. 风险与待确认事项

1. **LLM 辅助抽取的依赖**：指标/预警解析建议"规则为主、LLM 为辅"，避免构建时强依赖外部模型；需确认是否允许构建期调用 LLM。
2. **向量维度**：embedding 模型与维度待定（1024/1536），影响 Milvus 配置。
3. **图件提取**：PDF 中的图需按页提取并分类（8 类），部分图（如叠加形势场）分类可能需人工确认。
4. **预警时间窗歧义**：相邻过程（如 7 月 23-26 与 7 月 28 日）的预警归属需人工复核清单兜底。
5. **"弱降水"归属**：按本文档归入暴雨族宽泛词，若业务要求独立灾种可后续加 `is_standard`。
6. **运行期是否保留旧 JSON 兼容层**：已确认无外部调用方，不重建兼容链路。
