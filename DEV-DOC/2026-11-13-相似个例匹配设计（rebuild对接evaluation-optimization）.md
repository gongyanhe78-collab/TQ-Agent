# 相似个例匹配设计（codex/rebuild 对接 codex/evaluation-optimization）

> 文档状态：**已实施（2026-11-14）**。实现与验证记录见 §9。
> 目标分支：`codex/rebuild`（工作目录 `D:\QiuZhao\risk-master092416\risk-master`）
> 参考基准：`codex/evaluation-optimization` 分支 `backend/app/agents/smart_case_match/`（README + 全量源码）
> 关联文档：`DEV-DOC/2026-11-11-Supervisor多智能体架构设计.md`、`DEV-DOC/2026-11-10-storage-layer-design.md`、`DEV-DOC/2026-11-11-可观测性选型对比与Langfuse接入方案.md`、`DEV-DOC/2026-11-12-受约束查询DSL与多智能体编排设计.md`

> **修订记录（2026-11-13）**：
> - 返回数量固定为 **top3**（相似度最高的 3 个），移除可配置 `top_n`；
> - 响应协议移除 `audit` 字段，可观测性统一走 **Langfuse**；
> - 新增 §5.10“主 Agent 集成与多 Agent 通信模型”（AgentCard 暴露 + Deep Agents 注册 + 通信模型澄清）。
> - 主 Agent 暴露方式确定为**方式 B**（Deep Agents 子 Agent `smart_case_match_agent`），并新增 §5.10.2.1“多轮追问与上下文延续”（`previous_results` + `follow_up` 短路径）。

---

## 1. 背景与目标

### 1.1 背景

rebuild 重建版目前具备：PG 权威个例库（`case_record` + 灾种/区域/指标/预警子表）、Milvus 文本 chunk 向量库与个例画像向量库、SeaweedFS 图件对象存储、DashScope 聊天/Embedding/Rerank 三模型客户端、Langfuse 可观测性。**但缺少“相似个例智能匹配”能力**——即：给定一个新灾害过程（灾种/区域/时间/实况/环流/强度描述），从历史个例库中选出相似度最高的 **3 个** 高质量相似个例，并输出匹配理由、逐例参考经验、关键差异、历史证据和跨个例综合预报提示。

旧分支 `codex/evaluation-optimization` 中已有成熟实现 `backend/app/agents/smart_case_match/`（8 节点 LangGraph 工作流，本地 JSON 数据源）。用户要求：**以旧分支为参照，结合 rebuild 的存储/模型/观测能力，形成一份详细设计文档**，先不改代码。

### 1.2 目标

1. 完整承接旧分支的 8 节点业务流程与评分/选择/降级策略，保留其业务正确性；
2. 数据层全部替换为 rebuild 的 PG + Milvus + 对象存储，去掉本地 JSON 依赖；
3. LLM 调用统一走 rebuild 的 `DashScopeChatClient`（含 function calling），协议仍用旧分支的严格 Pydantic 模型；
4. 可观测性统一走 Langfuse（trace/span/generation），响应协议**不再包含** `audit` 字段；
5. 提供同步 `search` 接口 + 阶段二 SSE 流式接口，接入 `create_app` 路由。
6. 固定返回 **top3**；集成进主 Agent（暴露能力描述，让主 Agent 知道何时委派，§5.10）。

### 1.3 非目标（本次明确不做）

- 不改动现有 supervisor / 主问答链路；相似个例匹配作为**独立路由能力**先行落地（后续作为主 Agent 的可委派子 Agent/工具接入，见 §5.10）；
- 返回数量不提供可配置 `top_n`（固定 top3）；
- 响应协议不包含 `audit` 字段（节点状态统一进 Langfuse 与日志）；
- 不做 PDF 导出、不做前端页面（rebuild 仓库无前端 src）；
- 不做会话持久化/多轮记忆（SSE 接口为单轮）。

---

## 2. 旧分支能力盘点（参照物）

### 2.1 模块目录与职责

旧分支 `backend/app/agents/smart_case_match/` 结构（`git ls-tree` 实证）：

```text
smart_case_match/
├── agent.py                    # SmartCaseMatchAgent：组装 store/模型/图，run() 同步入口，SSE 流式入口，health/image_path/chunk_detail
├── schemas.py                  # 请求/响应/内部状态协议（SmartCaseMatchRequest/Response、SmartCaseState）
├── router.py（原模块内路由，rebuild 需重建）  # 页面 + 接口
├── workflow/
│   ├── graph.py                # 8 节点单向 StateGraph 拓扑
│   ├── nodes.py                # 节点实现：审计计时、EVIDENCE_TOPIC_TERMS 主题过滤、双并发逐例提炼+重试
│   └── progress.py             # 进度状态管理（SSE 用）
├── matching/
│   ├── matching.py             # normalize_query / structured_recall / add_semantic_scores / fuse_scores
│   ├── dimension_profiles.py   # 按灾种差异化的动态维度配置（generic/snow/precipitation/wind/temperature/heat/visibility/sand）
│   ├── selection.py            # apply_llm_tie_break / select_cases / _diversified
│   ├── semantic_rerank.py      # ChunkRerankHit + rerank_semantic_hits（called/not_available/failed/skipped_no_hits）
│   ├── enrichment.py           # 入选个例正文精选（≤6 chunk）、历史预警抽取、证据图片准备
│   ├── natural_query.py        # 自然语言 → 结构化解析（LLM）
│   └── query_taxonomy.py       # 灾种/区域业务枚举（与 rebuild 的 domain/taxonomy.py 同源）
├── llm/
│   ├── llm_schemas.py          # StrictLlmModel 严格输出协议（extra="forbid"）+ 全部 LLM 输出模型
│   ├── llm_service.py          # 统一调用入口（rerank 重排 / 逐例提炼 / 综合研判）
│   └── text_quality.py         # 文本质量约束（业务书面语、防拼接等）
├── infrastructure/
│   ├── data_store.py           # LocalCaseDataStore：本地 JSON 读取 + chunk→case 反向索引 + 图片路径解析 + health
│   ├── audit_log.py            # 独立 JSON 审计落盘
│   └── stream_events.py        # SSE 事件编码
├── pages/                      # chat_page.html / conversation_page.html（rebuild 不做）
├── data/                       # 本地标准个例/chunk/图片/离线建库脚本（rebuild 不用）
├── tests/                      # Agent、模型链路、质量与评分测试
└── docs/                       # 设计审查、合并记录、bug 记录
```

### 2.2 8 节点 LangGraph 工作流

`workflow/graph.py` 为单向 8 节点 StateGraph（`SmartCaseState` TypedDict）：

```
normalize_input → structured_recall → semantic_supplement → rank_and_select
   → enrich_cases → extract_case_references → synthesize_forecast_tips → assemble_result → END
```

两大阶段：“选得准”（前 4 节点：召回+排序）→“用得好”（后 4 节点：富化+研判）。

- `normalize_input`：合并表单字段与自然语言补充 → 统一查询画像 `query`（灾种/区域/月份/语义 query_text/top_n(固定3)/diversity_mode/include_images），加载全库个例。
- `structured_recall`：对全库按落区/灾种/时间三维计算结构化分，保留前 15～40 个候选。
- `semantic_supplement`：**只在结构化候选所属 chunk 内**算 Embedding 余弦 + 专用 Rerank 精排，融合为语义分。
- `rank_and_select`：结构化×0.65 + 语义×0.35 融合 → LLM 近分微调（只打破 0.08 内平局）→ 质量门槛截断 + 多样性选择 → 补 rank/historical_year。
- `enrich_cases`：为入选个例准备相关正文（≤6）、证据图片（≤6）、过程前历史预警（预警关键词 + 发布时间早于过程开始日期）。
- `extract_case_references`：逐例独立 LLM 提炼（默认双并发 `CASE_REFERENCE_MAX_WORKERS=2`，重试退避 0.8s）：`reference_points`（2～4 条，必须绑真实 chunk_id）/ `similarities` / `differences` / `warning_references`；`_validate_reference_evidence` 校验 chunk_id 真实存在 + 主题一致，失败用规则摘要降级。
- `synthesize_forecast_tips`：跨个例综合 → `forecast_summary` + 3～6 条 `forecast_tips`（每条带 focus_object/possible_bias/suggested_action/support_case_ids/evidence_chunk_ids/consensus_level/confidence）；只接受 `VALID_REFERENCE_SOURCES = {"llm_valid", "llm_repaired"}` 来源，排除规则摘要进共识。
- `assemble_result`：校验证据，组装为 `SmartCaseMatchResponse` 稳定输出契约。

---

### 2.3 评分口径（旧分支）

**结构化分**（README 口径，实际权重由 `dimension_profiles.py` 按灾种动态提供，默认 generic 为 `{"area": 0.30, "disaster": 0.50, "temporal": 0.20}`）：

```text
structured_score = area_score × w_area + disaster_score × w_disaster + temporal_score × w_temporal
```

- 缺省维度不参与计算，其余权重自动归一化；用户没提的维度权重归零。
- 落区分：`area_score = 0.65 × query_coverage + 0.35 × jaccard`。规则细节：
  - 查询为具体地市、个例为“全省型”落区 → 最高限制 `0.68`（防全省个例霸榜）；
  - 个例为具体地市且有有效重叠 → `+0.08`（局地落区匹配的业务价值）；
  - 查询明确区域但个例区域完全不重合 → 结构化总分再 `× 0.5`。
- 灾种分：参考个例标题 + 标准化灾种字段，用灾种族谱处理父子关系（如“暴雨”查询命中“大暴雨/强降水/短时强降水”给次高分）；灾种 gate：`_has_strong_disaster_match`，灾种分 < 0.45 → 总分 `× 0.35`；标题未命中查询灾种 → `× 0.35`。
- 时间分：以月份为主，12 月与 1 月按相邻月份处理；持续天数最多 15% 修正；历史年份只用于同分解释，不压过季节相似度。

**语义分与融合分**（代码 `fuse_scores` 为权威口径，README 中 0.55/0.45 为旧版说明）：

```text
semantic_score = 向量余弦分 × 0.70 + Rerank 顺序分 × 0.30
（Rerank 不可用时保留每例 top2 向量 chunk 的平均分）
retrieval_score = structured_score × 0.65 + semantic_score × 0.35
```

- 语义只对结构化候选内的 chunk 计算；Embedding 不可用或维度不一致 → 直接使用结构化分，不删除有效候选（语义缺失不惩罚，`_with_neutral_semantic` 补空字段）。

**LLM 重排约束**（`selection.py`）：

- `TIE_SCORE_GAP = 0.08`：融合分差 > 0.08 的候选组不允许 LLM 推翻顺序；
- `TIE_COMPATIBILITY_GAP = 0.12`：动态兼容度差距 > 0.12 不视为平局；
- 动态指标评估（LLM 输出 `dimension_scores`）**只允许降权**：`penalty_factor = penalty_floor + penalty_span × compatibility`（默认 floor 0.55 / span 0.45），避免模型用模糊语义抬高不一致个例；
- 同批已有有效评估时，完全缺动态证据的候选按 `penalty_floor` 降权，不能保留未经约束的高分。

**选择门槛**（`select_cases`）：

- `MIN_STRUCTURED_SCORE = 0.30`：低于该值的个例不合格；
- 兜底：一个合格都没有但第一名 ≥ 0.15 → 至少给 1 个（避免空结果）；
- 数量不足：合格 < min(3, requested) → 加 warnings“未使用低相关个例补足数量”，不强行补足；
- 多样性：`moderate` 模式同一 `source_pdf` 最多选 2 个，不足再从 deferred 队列按原序回填；`off` 直接取前 N；
- 补字段：`rank`（1 起）、`historical_year`（从日期/来源文件名正则提取 `20xx`）。

### 2.4 LLM 严格输出协议（旧分支）

`llm/llm_schemas.py` 全部继承 `StrictLlmModel`（`ConfigDict(extra="forbid")`，拒绝模型临时新增字段，防协议静默漂移），使用 `StrictStr / StrictFloat / StrictInt`：

| 协议模型 | 用途 | 关键字段 |
|---|---|---|
| `NaturalQueryOutput` | 自然语言 → 结构化 | process_name/date_expression/date_evidence/start_date/end_date/date/disaster_types（`EnumEvidence[]`）/affected_areas/observation_description/circulation_description/intensity_description/metric_descriptions/raw_query |
| `CandidateAssessment` | 候选动态指标兼容度 | case_id/dimension_scores/missing_dimensions/metric_scores/missing_metrics/mechanism_score/intensity_score |
| `CandidateRerankOutput` | 候选重排 | ordered_case_ids + candidate_assessments[] |
| `CaseReferencePoint` | 单条历史参考 + 证据 | text + evidence_chunk_ids[] |
| `CaseReferenceOutput` | 逐例提炼 | match_reasons[]/reference_points[]/similarities[]/differences[]/warning_references[] |
| `ForecastSummaryOutput` | 综合摘要 | similarity_assessment/core_features[]/main_risk/confidence/support_case_ids[] |
| `ForecastTipOutput` | 单条预报提示 | priority/focus_object/possible_bias/suggested_action/support_case_ids[]/evidence_chunk_ids[]/consensus_level/confidence |
| `ForecastSynthesisOutput` | 综合研判整体 | forecast_summary + forecast_tips[] |

另有 `normalize_legacy_enum_items()` 兼容旧模型字符串数组 → 统一转为 `EnumEvidence` 后再校验。

---

### 2.5 质量门槛、多样性与降级策略（旧分支）

**降级矩阵**（必须原样保留）：

| 故障点 | 降级方式 |
|---|---|
| Embedding 失败 | 纯结构化排序（不删候选） |
| Rerank 失败/不可用 | 保留向量余弦排序（状态 not_available/failed） |
| LLM 候选重排失败 | 保留融合分顺序 + warnings |
| 单个例提炼失败 | 规则句子摘要（不进共识，来源标记非 VALID） |
| 综合生成失败 | 按逐例参考生成保守提示，降低置信度 |
| 高质量个例不足 | 返回实际数量 + warnings，不强行补足 |

**防伪关联**：

- `EVIDENCE_TOPIC_TERMS`：参考经验/文字证据/图片图注共用同一套业务主题词（降水/风/温度/雪/环流/雷达/沙尘/能见度/对流），仅凭同页或同 chunk 不产生伪关联；
- `QUERY_TOPIC_COMPATIBILITY`：当前查询主题允许使用的辅助证据主题集合（如“雪”过程可由温度场/环流/雷达图支撑，但普通降水量图不自动作为雪类证据）；
- `_validate_reference_evidence`：LLM 只能选择真实存在的 chunk_id，且主题一致；返回未知 chunk_id 会被过滤。

**模型调用次数预算**（一次完整匹配）：

1. 1 次 Embedding（查询向量）
2. 1 次 Rerank（候选 chunk 精排，最多 100 条，正文截断 1800 字）
3. 1 次 LLM 候选重排（前 15 个候选正文）
4. N 次 LLM 逐例提炼（每入选个例 1 次，双并发）
5. 1 次 LLM 综合研判

### 2.6 可观测性与审计（旧分支）

- 日志前缀 `[SmartCaseMatch][Embedding] / [Rerank] / [LLM] / [Data]`，只记录任务名、模型名、数量、耗时与错误，不记密钥与完整业务正文；
- 响应 `audit` 字段：`embedding_status`、`semantic_rerank_status`、`llm_rerank_status`、`reference_statuses`、`synthesis_status`、各节点耗时与计数；
- `candidate_rank_audit`：候选阶段完整决策轨迹（LLM 排序前后分数、降权明细）；
- 独立 JSON 审计落盘（`infrastructure/audit_log.py`，rebuild 可改由 Langfuse 承担，见 §5.7）。

---

## 3. rebuild 可复用能力映射

### 3.1 数据与存储层（替换本地 JSON）

| 旧分支（本地 JSON） | rebuild 对应能力 | 模块路径 |
|---|---|---|
| `standard_cases1.json` 全量个例 | `find_cases(settings, filters, limit)` 按结构化条件查 PG 个例；`load_cases_by_ids(settings, case_ids)` 按白名单批量装载权威事实（含灾种/区域/指标/预警） | `backend/app/storage/postgres/query_repository.py` |
| `QueryFilters`（灾种/区域/年份/日期/月日/指标阈值） | 与旧分支 `query` 画像字段一一对应，`build_case_filter_sql` 支持灾种家族展开、区域别名展开、时间窗、指标阈值 | `backend/app/services/query/models.py` |
| `chunks.json` 段落向量库 | `MilvusHybridRetriever.search_chunks(question, embedding, case_ids, top_k)`（dense + BM25 + RRF，可 case_ids 白名单过滤），返回 `ChunkEvidence`（chunk_id/case_id/case_code/chunk_type/title/text/score/seq） | `backend/app/services/vector/hybrid.py` |
| 个例画像向量（本地） | `search_cases(embedding, case_ids, top_k)` 个例画像向量召回；`get_case_embedding(case_id)` 读参照个例画像向量 | 同上 |
| 个例→chunk 反向索引 | Milvus chunk 自带 `case_id` 字段，无需再建本地反向索引；`case_ids_for_chunk` 可由 `ChunkEvidence.case_id` 直接得到 | 同上 |
| `image_metadata.json` 图片 | `object_lookup_images(settings, params)` → `load_image_evidence` → `presigned_get_url` 生成短期访问 URL（不暴露内部路径） | `backend/app/agents/tools/object_tools.py`、`backend/app/services/query/evidence.py`、`backend/app/storage/postgres/image_repository.py`、`backend/app/storage/minio/objects.py` |
| 历史预警（从 chunk 文本抽取） | PG `case_record` 关联预警表，`CaseEvidence.warnings`（WarningEvidence：issue_time/warning_type/level/area_text/content）——比旧分支更权威，直接按 `issue_time < start_date` 过滤即可 | `backend/app/services/query/models.py` |

> 数据规模提示：rebuild 当前 PG 个例约 24 个（旧分支本地库更多），结构化召回 + 语义补充可能天然不足 3 个（top3）；必须保留“数量不足返回实际值 + warnings”策略（§5.6），不要强行补足。

---

### 3.2 模型客户端

| 旧分支 | rebuild 对应能力 | 模块路径 |
|---|---|---|
| 自建 embedding 客户端 | `DashScopeEmbeddingClient.embed_query(text)` / `embed_texts(texts)`（维度校验、批量、超时） | `backend/app/services/model_client/embedding.py` |
| 自建 rerank 客户端 | `DashScopeRerankClient.rerank(question, hits: list[ChunkEvidence], top_n)`，`is_available()` 状态检查，输入已按“标题：…\n内容：…”组文 | `backend/app/services/model_client/rerank.py` |
| 自建 LLM 客户端（含协议解析） | `DashScopeChatClient.chat(messages, tools=None, temperature=0.1)` 支持 OpenAI 兼容 function calling，返回 `{"content", "tool_calls", "usage"}`；另有 `answer`/`stream_answer` | `backend/app/services/model_client/chat.py` |
| 三个客户端由 Agent 构造注入 | rebuild `build_container()` 已统一构造 `chat / embedding / reranker / vector / retrieval`，SmartCaseMatchAgent 可直接复用同一批客户端 | `backend/app/services/container.py` |

### 3.3 领域词表与意图解析

| 旧分支 `query_taxonomy.py` | rebuild 对应能力 | 模块路径 |
|---|---|---|
| `STANDARD_DISASTER_TYPES`（17 个） | 同词表（17 个） | `backend/app/domain/taxonomy.py` |
| `DISASTER_FAMILY`（灾种族谱） | `DISASTER_FAMILY` + `expand_disaster_family(code)` | 同上 |
| `SHANXI_CITIES`（11 市） | 同词表 + `expand_area(name)`（区域别名→地市展开）、`scan_regions`、`region_names_for_match` | 同上 |
| `AREA_ALIASES`（晋北/晋南/山西中部…） | 同词表（20 个区域别名） | 同上 |
| 自然语言日期/灾种/区域抽取 | `parse_query_intent(question, explicit_filters, top_k)`（确定性规则：灾种/区域/年份/月日窗/指标/比较多目标），可复用其内部 `_extract_disasters/_extract_regions/_with_inferred_dates` 逻辑 | `backend/app/services/query/intent.py` |

> 取舍：旧分支 `normalize_query` 针对“表单 + 自然语言混合”做了定制抽取；rebuild 的 `parse_query_intent` 已具备同等级别的灾种/区域/日期/指标抽取能力。设计上**复用 `parse_query_intent` + taxonomy 词表**，仅补充表单字段合并与 `query_text` 拼接（见 §5.4 节点 1）。

### 3.4 可观测性（Langfuse 替代旧 audit）

| 旧分支 | rebuild 对应能力 | 模块路径 |
|---|---|---|
| 日志 + audit dict + JSON 落盘 | `root_trace_scope(name, trace_id)` 根 trace；`child_trace_scope(name, as_type, input)` 子 span/agent/generation；`traced_tool(name, count_key)` 工具埋点；`update_observation(obs, output=..., usage_details=...)` | `backend/app/core/langfuse.py` |
| 请求贯穿 ID | HTTP middleware `X-Request-Id` + `set_request_id/current_request_id` | `backend/app/main.py`、`backend/app/core/langfuse.py` |

### 3.5 应用入口与容器

- 路由注册：rebuild `create_app()` 目前只 `app.include_router(query_router)`；新增 `smart_case_match` 路由在此追加 `app.include_router(...)` 即可（示例见 `backend/app/api/routes/query.py`）。
- 配置：`Settings`（`backend/app/core/config.py`）已有 `dashscope_* / rerank_* / milvus_* / object_* / langfuse_*` 全部所需项；SmartCaseMatch 专属参数（候选上限、证据图片数、并发数等）可先沿用旧分支常量，或新增 `smart_*` 配置键（§5.8）。

---

## 4. 差异分析与设计取舍

### 4.1 差异总览

| 领域 | 旧分支 | rebuild 现状 | 处理方式 |
|---|---|---|---|
| 数据源 | 本地 JSON（标准个例 + chunk + 图片元数据） | PG 权威个例 + Milvus chunk/画像向量 + SeaweedFS 图片 | 新增 `PgMilvusDataStore` 适配层（§5.3） |
| 输入 | 结构化表单 + 自然语言双入口 | 无 smart_case_match 入口 | 新增路由（§5.2），先做同步 search |
| 语义分 | 候选内 chunk 余弦（每例 top2 平均） | `search_chunks` 可带 case_ids 白名单 | 用 `search_chunks` 一次取候选内 chunk，再按 case_id 聚合语义分（§5.4 节点 3） |
| LLM 结构化 | 独立 llm_service + 协议模型 | `DashScopeChatClient.chat` 支持 function calling | 协议模型直接搬 `StrictLlmModel` 系，调用走 `chat(tools=...)` + tool_calls 解析（§5.5） |
| 历史预警 | 从 chunk 文本正则抽取 | PG 预警子表（WarningEvidence） | 直接用 `CaseEvidence.warnings` 按发布时间过滤，更可靠 |
| 多样性 key | `source_pdf` | PG 无 source_pdf 字段 | 用 `case_code` 前缀（来源文档）或新增 `source_file` 列（§5.6 开放问题） |
| 观测 | 日志 + audit + JSON 落盘 | Langfuse trace/span/generation | 统一走 Langfuse，响应不再含 audit（§5.7） |
| 返回数量 | 3～5（top_n 可配） | 固定 3 | 固定 top3，移除 top_n 配置（§5.6） |
| 主 Agent 集成 | 无 | AgentCard 注册 + Deep Agents 工具/子 Agent | AgentCard + smart_case_match_search（§5.10） |
| 页面/SSE | pages/ + stream_events | 无前端 src | 阶段二再做 SSE 接口，页面不做 |
| 进度 | workflow/progress.py 内存进度 | 无 | 阶段二用内存 map 存进度（同旧分支） |

### 4.2 关键取舍决策（D1～D9）

- **D1 流程骨架**：保留 8 节点单向工作流，不重构为 supervisor 式 agent 循环。理由：相似个例匹配是确定性的“检索→排序→富化→研判”管线，不是多轮任务规划；旧分支已用生产验证过。
- **D2 是否用 LangGraph**：rebuild 已有 `langgraph` 依赖（supervisor/deep agent 在用）。建议**沿用 LangGraph StateGraph**，与旧分支拓扑一致、测试可平移；不引入新框架。若想降低复杂度，也可把 8 节点退化为顺序函数调用（等价 DAG），但为保证“可观测节点 + 单点可测”，优先保留 StateGraph。
- **D3 数据源替换**：全部走 PG/Milvus/对象存储，**不复刻本地 JSON 建库**；`PgMilvusDataStore` 只做只读适配，接口签名尽量对齐旧 `LocalCaseDataStore`（`get_case/get_chunk/get_case_chunks/case_ids_for_chunk/get_case_images/health`），让 `matching.py / enrichment.py / selection.py` 纯逻辑可直接复用。
- **D4 语义检索范围**：旧分支先结构化召回再在候选内做向量；rebuild 更简单可靠的做法是——`structured_recall` 用 PG `find_cases` 拿到 case_ids 白名单 → `search_chunks(question, embedding, case_ids, top_k)` 一次混合召回候选内 chunk → 按 case_id 聚合（每例取 top2 chunk 平均）→ Rerank。既保留“结构化约束优先”语义，又避免全库无关 chunk 干扰。
- **D5 LLM 调用方式**：统一走 `DashScopeChatClient.chat(tools=...)`（function calling），把旧分支每个 LLM 任务的输出协议注册为 tools 的 `parameters`（JSON Schema 由 Pydantic `model_json_schema()` 生成）；解析 `tool_calls[0].function.arguments` JSON → Pydantic 校验。失败/缺 tool_calls 时按降级策略处理（§5.5）。
- **D6 双入口**：结构化 `SmartCaseMatchRequest` 同步接口（Phase 1）先行；自然语言 `NaturalLanguageMatchRequest` + SSE（Phase 2）复用同一 8 节点管线（`natural_query` 节点把自然语言先转结构化，再进 `normalize_input`），不重复开发召回/排序逻辑。
- **D7 固定返回 top3**：业务只需给用户展示相似度最高的 3 个。`SmartCaseMatchRequest` 移除 `top_n`；`select_cases` 固定 requested_count=3；`diversity_mode` 保留（默认 moderate，防 top3 全来自同一文档）。
- **D8 去掉 audit，观测统一 Langfuse**：`SmartCaseMatchResponse` 移除 `audit` 字段；节点状态/耗时/`llm_status` 等全部写进 Langfuse observation（output/metadata）与 `[SmartCaseMatch]` 日志；Langfuse 未启用时仅日志兜底，不回传给调用方。
- **D9 主 Agent 集成 + 多 Agent 通信模型**：smart_case_match 作为子 Agent 接入现有 A2A 体系——新增 `AgentCard`（注册进 `protocol/registry`）+ Deep Agents 子 Agent spec（**确定为方式 B：注册为 `smart_case_match_agent`**，支持会话内多轮追问多次委派）。通信模型明确为：**子 Agent 直接访问数据库（各自白名单工具），子 Agent 之间不直接通信，主 Agent 是唯一编排者**；smart_case_match 是自包含只读管线，主 Agent 首次委派一次即可拿到结果，追问时再次委派并携带 `previous_results`/`follow_up` 上下文（详见 §5.10）。

---

## 5. 详细设计

### 5.1 新增目录与文件

建议在 `backend/app/agents/` 下新建 `smart_case_match/`（镜像旧分支命名；rebuild 已有占位空目录 `smart_match/`、`case_multidim/` 只有 `__init__.py` 文档串，本次不动它们，避免误删，后续如需再清理）：

```text
backend/app/agents/smart_case_match/
├── __init__.py                # 模块说明
├── agent.py                   # SmartCaseMatchAgent：组装 data_store/模型客户端/图；run() 同步、stream() SSE、health()
├── router.py                  # FastAPI APIRouter（search/health/progress/stream）
├── agent_card.py              # AgentCard：暴露给主 Agent / LLM 的能力描述（§5.10）
├── schemas.py                 # 从旧分支搬运：SmartCaseMatchRequest/NaturalLanguageMatchRequest/SmartCaseMatchResponse/SmartCaseState
├── workflow/
│   ├── __init__.py
│   ├── graph.py               # 8 节点 StateGraph（拓扑与旧分支一致）
│   ├── nodes.py               # 节点实现（重建版，注入 rebuild 服务）
│   └── progress.py            # 内存进度表（SSE 用）
├── matching/
│   ├── __init__.py
│   ├── matching.py            # normalize_query（适配 rebuild）/ structured_recall（PG 版）/ add_semantic_scores（Milvus 版）/ fuse_scores
│   ├── dimension_profiles.py  # 从旧分支直接搬运（纯配置，零依赖）
│   ├── selection.py           # 从旧分支直接搬运（TIE_*/MIN_STRUCTURED_SCORE/多样性）
│   ├── semantic_rerank.py     # 适配 rebuild DashScopeRerankClient（输入 ChunkEvidence）
│   └── enrichment.py          # 适配 PG 事实 + 对象存储图片 + PG 预警
├── llm/
│   ├── __init__.py
│   ├── llm_schemas.py         # 从旧分支直接搬运 StrictLlmModel 系协议
│   └── llm_service.py         # 重建版：基于 DashScopeChatClient.chat(tools=...) 的调用封装
└── infrastructure/
    ├── __init__.py
    └── data_store.py          # PgMilvusDataStore（§5.3）
```

> 纯配置/纯逻辑文件（`dimension_profiles.py`、`selection.py`、`llm_schemas.py`、`query_taxonomy.py` 词表）可从旧分支直接平移，仅在 import 路径上适配；IO 类文件（`data_store.py`、`matching.py` 的召回部分、`enrichment.py`、`semantic_rerank.py`、`llm_service.py`、`nodes.py`）需要按 rebuild 服务重写。

### 5.2 API 路由

在 `backend/app/api/routes/` 下新增 `smart_case_match.py`（或在模块内自带 `router.py` 再被 `create_app` include，推荐后者——模块自治，路由与业务同目录）。`create_app()` 中追加 `app.include_router(smart_case_match_router)`。

**Phase 1（同步）**：

```text
POST /api/smart-case-match/search        # 同步完整匹配，请求体 SmartCaseMatchRequest
GET  /api/smart-case-match/health        # 数据源/模型就绪状态（PG 个例数、Milvus 连通、对象存储、三模型 is_available）
```

- `search` 校验：至少提供灾种、区域、日期（start/end/date）或 raw_query 之一，否则 422（沿用旧分支 `@model_validator`）。
- 响应：`SmartCaseMatchResponse`（run_id/status/query_summary/matched_cases(≤3)/forecast_summary/forecast_tips/warnings），`status` ∈ completed/degraded/failed；**不含 `audit`**（节点状态进 Langfuse，§5.7）。
- 依赖注入：从 `app.state.container` 取 `settings / chat / embedding / reranker / vector`，构造单例 `SmartCaseMatchAgent`（懒加载缓存，避免每请求重建连接）。
- 返回数量固定 **top3**：请求体不支持 `top_n` 配置，选择逻辑固定取相似度最高的 3 个；不足 3 个返回实际数量 + warnings（§5.6）。

**Phase 2（流式 + 进度）**：

```text
POST /api/smart-case-match/conversation/stream    # SSE，请求体 NaturalLanguageMatchRequest
GET  /api/smart-case-match/progress/{progress_id} # 查询任务进度
```

- SSE 事件顺序（同旧分支）：`accepted → parsed_query → stage(节点名+百分比) → matched_cases → forecast → completed → error`。
- `progress` 用进程内 dict（key=progress_id，值=阶段/消息/百分比），不做持久化。

### 5.3 数据适配层 PgMilvusDataStore

`infrastructure/data_store.py` 新实现 `PgMilvusDataStore`，接口对齐旧 `LocalCaseDataStore`（保持 `matching.py/enrichment.py/selection.py` 可复用），内部全部走 rebuild 存储：

```python
class PgMilvusDataStore:
    """只读适配：PG 权威事实 + Milvus chunk/画像向量 + 对象存储图片。"""

    def __init__(self, settings, vector_retriever, embedding_client,
                 case_finder=find_cases, case_loader=load_cases_by_ids,
                 image_finder=find_images_for_cases, url_builder=presigned_get_url,
                 max_images=6):
        ...

    # —— 对应旧 LocalCaseDataStore 的能力 ——
    def list_cases(self, filters: QueryFilters, limit: int = 200) -> list[dict]   # → find_cases
    def get_case(self, case_id: str) -> dict | None                               # → load_cases_by_ids([case_id])[0]
    def get_cases(self, case_ids: list[str]) -> list[dict]                        # → load_cases_by_ids（保序）
    def search_case_chunks(self, question: str, embedding: list[float],
                           case_ids: list[str] | None, top_k: int) -> list[ChunkEvidence]  # → search_chunks
    def get_case_embedding(self, case_id: str) -> list[float] | None              # → get_case_embedding
    def get_case_images(self, case_ids: list[str], disasters: list[str],
                        limit: int = 6) -> list[dict]                             # → load_image_evidence/presigned URL
    def get_prior_warnings(self, case: dict, case_start: date) -> list[dict]      # → CaseEvidence.warnings 按 issue_time < start 过滤
    def health(self) -> dict                                                      # → PG 个例数 / Milvus 连通 / 对象存储 / 模型状态
```

设计要点：

1. **权威事实装载**：`get_cases` 只输出 PG `_BASE_SELECT` + 子表装载后的字典（含 `case_id/case_code/title/start_date/end_date/summary/weather_facts/circulation_desc/intensity_desc/disasters/regions/metrics/warnings`），比旧分支 JSON 更完整；
2. **候选内语义检索**：`search_case_chunks` 直接复用 `MilvusHybridRetriever.search_chunks` 的 `case_ids` 白名单参数，一条调用完成“候选内 chunk 混合召回”，不再需要旧分支的逐例余弦遍历；
3. **chunk→case 反向索引**：Milvus chunk 自带 `case_id`，`case_ids_for_chunk(chunk_id)` 改为对已召回 chunk 列表做 `case_id` 分组缓存，不额外查询；
4. **图片**：返回 `{image_id/url/caption/source_case_id/disasters}`，只暴露预签名 URL，不暴露内部路径（旧分支 `resolve_image_path` 逻辑废弃）；
5. **历史预警**：优先用 PG 预警子表（`WarningEvidence`），`issue_time < case.start_date` 过滤；PG 无预警记录时降级为旧分支的“chunk 文本正则抽取”兜底；
6. **health()**：`status=ok/degraded`，字段 `case_count/chunk_count_available/image_count/missing_*`，语义与旧分支对齐，供 `/health` 与 Langfuse 元数据使用。

---

### 5.4 节点落地映射（8 节点 → rebuild 实现）

| 节点 | 旧分支实现 | rebuild 落地方式 |
|---|---|---|
| 1 `normalize_input` | `matching.normalize_query`：表单 + 自然语言合并，灾种/区域关键词抽取，日期/月份解析，拼 `query_text` | 复用 `parse_query_intent`（`backend/app/services/query/intent.py`）解析灾种/区域/日期/指标；再补：表单显式字段优先、自然语言补缺；`query_text` 由“灾种/区域/日期/实况/环流/强度”拼接。输出 `SmartCaseState["query"]`（含 `disaster_types/affected_areas/months/start_date/end_date/query_text/top_n(固定3)/diversity_mode/include_images/metric_descriptions`） |
| 2 `structured_recall` | 全库逐一算三维结构化分，保留 15～40 候选 | 两段式：① `find_cases(filters=QueryFilters(disasters, regions, months 窗))` 粗筛；② 对粗筛结果复用旧分支 `_area_score/_disaster_score/_temporal_score` 纯函数计算结构化分并排序。灾种 gate（<0.45 ×0.35、标题未命中 ×0.35）、区域不匹配 ×0.5、全省上限 0.68 等规则原样保留。候选不足时 warnings |
| 3 `semantic_supplement` | 候选内 chunk 余弦 top2 平均 + Rerank 精排 | ① `embedding.embed_query(query_text)`；② `store.search_case_chunks(query_text, embedding, case_ids=候选, top_k≈100)`；③ 按 case_id 聚合每例 top2 chunk 平均余弦分 → `semantic_score`；④ `DashScopeRerankClient.rerank(query_text, hits=ChunkEvidence[], top_n=100)` → 顺序分融入（0.70×余弦 + 0.30×顺序）。Embedding/Rerank 失败 → 降级纯结构化（§5.6） |
| 4 `rank_and_select` | fuse(0.65/0.35) → LLM 近分微调 → 门槛 + 多样性 | `fuse_scores` 原样复用；`llm_service.rerank`（前 15 候选，`CandidateRerankOutput`）→ `apply_llm_tie_break`（TIE_SCORE_GAP=0.08 / penalty_floor+span×compatibility 降权）→ `select_cases(requested_count=3)`（MIN_STRUCTURED_SCORE=0.30、第一名≥0.15 兜底、**固定取 top3**、moderate 多样性按 case_code 前缀分组、补 rank/historical_year） |
| 5 `enrich_cases` | `enrichment.enrich_selected_cases`：正文精选 ≤6、图片 ≤6、历史预警 | ① `store.get_cases(selected_ids)` 装权威事实；② `_select_relevant_chunks`（查询词 + 业务章节词 + 语义命中 ID 加权，数值单位句优先）——正文来源改为 `store.search_case_chunks` 已召回 chunk 或按 case_id 再取 chunk；③ `store.get_case_images(ids, disasters, limit=6)`；④ `store.get_prior_warnings(case)`（PG 预警子表优先）。输出 `relevant_chunks/case_context/historical_warnings/evidence_images` |
| 6 `extract_case_references` | 逐例独立 LLM（双并发 2、重试 0.8s），`_validate_reference_evidence` | `ThreadPoolExecutor(max_workers=2)` 逐例调用 `llm_service.extract_reference`（`CaseReferenceOutput` 协议）；校验：chunk_id 必须存在于该例已召回 chunk 集合 + `EVIDENCE_TOPIC_TERMS` 主题一致；失败 → 规则句子摘要（source 标记非 `llm_valid/llm_repaired`） |
| 7 `synthesize_forecast_tips` | 跨例综合 → `ForecastSynthesisOutput` | `llm_service.synthesize`：输入仅限 `VALID_REFERENCE_SOURCES` 来源的参考点；输出 `forecast_summary + 3～6 forecast_tips`；校验每条 tips 绑定真实 `support_case_ids/evidence_chunk_ids`；失败 → 按逐例参考生成保守提示 + 低置信度 |
| 8 `assemble_result` | 组装 `SmartCaseMatchResponse` + 证据校验 | 同旧分支：`matched_cases`（rank/case_id/title/日期/灾种/落区/retrieval_score/score_breakdown）、`match_reasons`（LLM 优先、失败用结构化理由）、`key_references/key_differences/similarities/historical_warnings/forecast_summary/forecast_tips/warnings`；`status` 按降级情况置 completed/degraded/failed；**不含 audit** |

**LangGraph 拓扑与旧分支完全一致**（`graph.py` 的 8 条边照搬），仅替换节点函数的依赖注入对象（store / embedding / reranker / llm_service）。

### 5.5 LLM 协议与调用方式

**协议定义**：`llm/llm_schemas.py` 直接从旧分支平移 `StrictLlmModel` 系（`extra="forbid"` + `StrictStr/StrictFloat/StrictInt`），确保输出协议不漂移。`VALID_REFERENCE_SOURCES = frozenset({"llm_valid", "llm_repaired"})` 一并平移。

**调用封装** `llm/llm_service.py`（重建版）统一走 `DashScopeChatClient.chat`：

1. **注册工具**：把每个 LLM 任务的输出协议 Pydantic 模型 `model_json_schema()` 转成 OpenAI 兼容 `tools=[{"type": "function", "function": {"name": "submit_result", "parameters": <schema>}}]`；
2. **系统提示**：任务说明（如“只输出一个 JSON，字段必须完整，不要新增字段”），并把业务约束（枚举、条数、证据绑定、书面语）写进 system；
3. **调用**：`chat(messages, tools=tools, temperature=0.1)` → 取 `tool_calls[0].function.arguments` → `json.loads` → Pydantic 解析（`extra="forbid"` 天然拦截多余字段）；
4. **协议修复**：解析失败时做一次“仅修复 JSON/缺字段”的重试（旧分支 `called_repaired` 语义），仍失败则按节点降级策略处理（§5.6），并把 `llm_status` 写进 Langfuse observation（`update_observation`）与日志；
5. **Langfuse**：`chat()` 内部已有 `child_trace_scope(name="chat.function_call", as_type="generation")` 埋点（非 A 路线时），工具调用参数摘要自动脱敏（`_summarize_params`），无需额外埋点；逐例提炼可再包一层 `child_trace_scope(name="smart_case.extract_reference.<case_id>", as_type="agent")`。

**自然语言解析**（Phase 2）：`matching/natural_query.py` 调用 LLM 输出 `NaturalQueryOutput`（或直接复用 `parse_query_intent` 的确定性规则 + LLM 补缺），结果并入 `normalize_input` 同一条管线，不重复实现召回/排序。

**不采用的方式**：不用旧的“无工具、纯提示词 JSON”调用（易漂移），也**不引入 `langchain` 的 `with_structured_output`**（rebuild 的 LangChain 依赖仅用于 callback 观测，避免扩大改动面）。函数调用 + Pydantic 严格校验足够稳定。

---

### 5.6 质量门槛 / 多样性 / 降级策略

**门槛（与旧分支一致）**：

- `MIN_STRUCTURED_SCORE = 0.30`（合格线）、第一名 ≥ 0.15 兜底给 1 个；
- 固定 top3：`select_cases` 请求数量恒为 3；合格 < 3 → warnings，不强行补足；
- `TIE_SCORE_GAP = 0.08` / `TIE_COMPATIBILITY_GAP = 0.12`：LLM 只微调近分平局；
- 动态评估只降权（`penalty_floor 0.55 + penalty_span 0.45 × compatibility`）。

**多样性 key 调整（差异点）**：

- 旧分支按 `source_pdf` 去重；rebuild PG 无该字段。设计决策：**优先用 `case_code` 前缀（即来源文档/批次标识，如 `2025-01-*` 或构建时写入的 source 段）作为多样性分组 key**；若 `case_record` 有 `source_file`/`source_doc` 字段则直接用它；都没有时，退化为“同 `case_code` 前 N 位分组”，并在 `warnings` 中说明。`_diversified` 算法本身（同 key ≤2 个，不足回填）不变。

**降级矩阵（rebuild 版）**：

| 故障点 | rebuild 触发条件 | 降级行为 |
|---|---|---|
| Embedding 失败 | `DashScopeEmbeddingClient.embed_query` 抛异常/未配置 key | 纯结构化排序，`embedding_status=not_available/failed`，warnings |
| Rerank 失败/不可用 | `is_available()` False 或调用抛异常 | 保留余弦排序，`semantic_rerank_status=not_available/failed` |
| LLM 候选重排失败 | `chat` 无 tool_calls / 解析失败 / 重试仍失败 | 保留融合分顺序，`llm_rerank_status=failed`，warnings |
| 单例提炼失败 | 协议解析失败 + 规则兜底 | 规则句子摘要，source 非 VALID，不进综合共识 |
| 综合生成失败 | `chat` 失败/解析失败 | 按逐例参考生成保守提示，`confidence` 降低，`synthesis_status=failed` |
| PG/Milvus 不可用 | 查询抛异常 | 返回 `status=failed` + 错误信息；若只是部分（如图片）不可用 → `status=degraded` |
| 候选/入选不足 | 库内个例少 | 返回实际数量 + warnings，不补足 |

**防伪关联（保留）**：`EVIDENCE_TOPIC_TERMS` / `QUERY_TOPIC_COMPATIBILITY` 两张主题表 + `_validate_reference_evidence`（chunk_id 必须真实存在且主题一致），从旧分支平移。

### 5.7 可观测性设计（Langfuse 统一，无 audit）

**Langfuse 埋点结构**（一次 search 请求）：

```text
root_trace_scope(name="smart_case_match", metadata={request_id, source="api", top_n=3})
├── span normalize_input
├── span structured_recall            (input={filters 摘要}, output={candidate_count})
├── span semantic_supplement          (embedding_status / rerank_status / semantic_case_count)
├── span rank_and_select              (llm_rerank_status / 候选数 / 入选数=≤3)
├── span enrich_cases                 (case_ids)
├── generation chat.function_call     (由 DashScopeChatClient 内部埋，参数自动摘要)
│     └── 逐例提炼 N 次（agent span 包裹）
├── span synthesize_forecast_tips     (synthesis_status)
└── span assemble_result              (status / matched_count)
```

要点：

1. **响应协议不含 `audit`**：所有节点状态与决策明细写入 Langfuse observation——节点 span 用 `child_trace_scope(name=f"smart_case.{node}", as_type="span", input=<脱敏摘要>, ...)`，`update_observation(obs, output=<计数/状态>, metadata=<状态快照>)` 写回输出与元数据；
2. **状态字段进 Langfuse**：`embedding_status / semantic_rerank_status / llm_rerank_status / reference_statuses / synthesis_status / node_elapsed_ms / candidate_rank_audit` 全部作为 span 的 output/metadata 记录，不随响应返回；
3. LLM 调用直接复用 `DashScopeChatClient` 现有埋点（`chat.function_call` generation + usage），避免重复；
4. 检索/图片工具如用函数形式，可加 `@traced_tool("smart_case.find_cases", count_key="cases")` 等装饰器；
5. **兜底**：Langfuse 未启用（`langfuse_enabled=False`）时，`[SmartCaseMatch]` 日志仍记录节点状态/耗时（只记任务名/模型名/数量/耗时/错误，不记密钥与完整正文），保证可排查。

### 5.8 配置项

- 复用现有 `Settings`（`dashscope_* / rerank_* / milvus_* / object_* / langfuse_*`），无需新增连接配置；
- 新增可选键（带默认值，`.env` 可覆盖），沿用 `smart_` 前缀：

```text
SMART_CASE_CANDIDATE_LIMIT=40        # structured_recall 候选上限（旧分支 15～40）
SMART_CASE_SEMANTIC_TOP_K=100        # 候选内 chunk 召回数（Rerank 输入上限）
SMART_CASE_MAX_EVIDENCE_IMAGES=6     # 每入选个例证据图片数
SMART_CASE_REFERENCE_MAX_WORKERS=2   # 逐例提炼并发
SMART_CASE_REFERENCE_RETRY_DELAY=0.8 # 提炼失败重试退避（秒）
SMART_CASE_CONTEXT_LIMIT=12000       # case_context 截断长度
```

> 若不想改 `Settings`，也可先沿用旧分支模块常量（`CASE_REFERENCE_MAX_WORKERS` 等），把配置化放到 Phase 1 验证后再做。

---

### 5.9 测试与验证

对齐 rebuild 现有测试布局（`backend/tests/unit/...`、`backend/tests/integration/...`，当前共 61 个测试文件）：

**单元测试（纯逻辑，无需外部依赖）**：

- `tests/unit/agents/smart_case_match/test_matching.py`：结构化分（落区覆盖率/Jaccard、全省上限 0.68、局地 +0.08、灾种 gate ×0.35、时间相邻月）、`fuse_scores` 0.65/0.35、`normalize_query` 表单+自然语言合并；
- `tests/unit/agents/smart_case_match/test_selection.py`：`apply_llm_tie_break`（0.08 平局窗口、只降权、缺证据 penalty_floor）、`select_cases`（固定 requested_count=3、0.30 门槛、0.15 兜底、不足 3 个 warnings、moderate 多样性同 key ≤2、回填、rank/historical_year）；
- `tests/unit/agents/smart_case_match/test_llm_schemas.py`：`StrictLlmModel` extra=forbid 拒绝多余字段、`CandidateRerankOutput/CaseReferenceOutput/ForecastSynthesisOutput` 各协议字段校验、`normalize_legacy_enum_items`；
- `tests/unit/agents/smart_case_match/test_data_store.py`：`PgMilvusDataStore` 各方法用注入的 fake case_finder/loader/vector/image 做纯逻辑测试（无真实 DB）。

**集成/真实调用验证（Phase 1 收尾）**：

- 起本地服务（PG/Milvus/SeaweedFS 已就绪），`POST /api/smart-case-match/search` 真实调用 1～2 个代表性查询（如“暴雨+短时强降水+晋南”、“寒潮+大风+晋北”）；
- 校验点：
  1. `matched_cases` **≤3 且按融合分降序**（结构化+语义融合分 > 0.30）；
  2. `forecast_summary / forecast_tips` 非空且每条 tips 绑定真实 `support_case_ids / evidence_chunk_ids`；
  3. `warnings` 只出现在真正的降级/不足场景；
  4. Langfuse 打开该请求 trace：8 个节点 span + N 个 generation 齐全、无 ERROR observation、工具参数摘要可见；
  5. Langfuse trace 中节点 span 的 output/metadata 记录了各阶段状态（embedding_status/llm_rerank_status/synthesis_status 等），响应不含 audit 字段。
- 回归：跑全量测试（rebuild 当前基线 253 tests passed），确认不影响 supervisor 主链路。

---

### 5.10 主 Agent 集成与多 Agent 通信模型

> 本节回答两个问题：① smart_case_match 如何让主 Agent 知道“何时调用我”；② 子 Agent 访问数据库是“子 Agent 之间直接通信”还是“通过主 Agent”。

#### 5.10.1 现状多 Agent 通信模型（先澄清事实）

rebuild 现有多 Agent 体系（`backend/app/agents/`，详见 `2026-11-11-Supervisor多智能体架构设计.md`）是 **“主 Agent 编排 + 子 Agent 直连存储”的星型结构**，关键事实：

1. **主 Agent 是唯一编排者**：拆解任务、决定调用哪个子 Agent、传递上下文（如 case_ids 白名单）、汇总证据；
2. **子 Agent 之间不直接通信**：pg_agent 产出的 case_ids 不会直接发给 milvus_agent，而是先返回给主 Agent，主 Agent 再以白名单形式传给下一个子 Agent；
3. **子 Agent 直接访问数据库**：pg_agent 内部直接调 `pg_find_cases`（PG）、milvus_agent 直接调 `milvus_search_chunks`（Milvus）、object_agent 直接调 `object_lookup_images`（对象存储）——数据库访问发生在子 Agent 内部，不经过主 Agent 中转；
4. **两种运行路径**：
   - **确定性 Supervisor 循环**（`backend/app/agents/supervisor/agent.py`）：规则驱动，固定串行 PG → Milvus → Object + 早停；子 Agent 通过 A2A `TaskMessage`/`ResultMessage` 被调用；
   - **Deep Agents harness**（`backend/app/agents/harness/deep_agents_runtime.py`）：主 Agent 是 LLM，`write_todos` 规划 + 工具调用/子 Agent 委派；子 Agent 以 `description + system_prompt + 工具白名单（isolated 模式）`暴露，主 Agent LLM 依据 description 决定何时委派。

消息流示意（现有 PG/Milvus/Object）：

```text
主 Agent（Supervisor 或 Deep Agents）
  │  TaskMessage{question, filters/slots}
  ▼
pg_agent ──(直接)──▶ PostgreSQL ──ResultMessage{cases, case_ids}──▶ 主 Agent
  │  TaskMessage{question, case_ids 白名单}
  ▼
milvus_agent ──(直接)──▶ Milvus ──ResultMessage{chunks}──▶ 主 Agent
  │  TaskMessage{case_ids, disasters}
  ▼
object_agent ──(直接)──▶ 对象存储 ──ResultMessage{images}──▶ 主 Agent（汇总回答）
```

#### 5.10.2 smart_case_match 的接入位置

smart_case_match 是**自包含的只读管线**（8 节点内部自行访问 PG/Milvus/对象存储 + 调 LLM），不需要主 Agent 编排 PG/Milvus/Object 三个子 Agent，也不需要与其他子 Agent 通信。对主 Agent 只暴露**一个高层入口**——**确定为方式 B：注册为 Deep Agents 子 Agent `smart_case_match_agent`**（主 Agent 会话内可多轮追问、多次委派）。

- **方式 B（已定）：注册为 Deep Agents 子 Agent `smart_case_match_agent`**
  - 在 `harness/deep_agents_runtime.py` 的 `build_subagent_specs()` 增加一条 spec：`description`（何时委派，**直接引用 `SMART_CASE_MATCH_AGENT_CARD` 保持单一事实源**）+ `system_prompt`（只用 `smart_case_match_search`）+ `tools=[smart_case_match_search]`，`mode="isolated"`；
  - `smart_case_match_search` 作为该子 Agent 白名单内的唯一工具保留（注册进 `build_runtime_tools()`），但**不加入主 Agent 的直接工具列表**；
  - `ALLOWED_TOOL_NAMES` 增加 `smart_case_match_search`；`_PRODUCTION_SYSTEM_PROMPT` 的“子 Agent”清单补一行（触发条件见 §5.10.3）；
  - **多轮追问设计**：子 Agent 输入增加可选 `previous_results`（上一次 `SmartCaseMatchResponse`）与 `follow_up` 追问文本——命中“为什么/解释/改条件再试”类追问时，优先基于 `previous_results`（score_breakdown/key_references）回答，避免重跑 8 节点全管线；只有条件实质变化才重跑（§5.10.2.1）。
- **方式 A（不采用，仅作记录）**：把整条管线注册为普通工具 `smart_case_match_search` 直接暴露给主 Agent。缺点：在主 Agent 视角是黑盒函数，缺少独立身份/预算/触发描述，不利于多轮追问时主动二次调用。A 的“工具层”代码在方式 B 中仍复用（作为子 Agent 白名单内工具），不浪费。
- 方式 B 基于 `SmartCaseMatchAgent.run()`（同步全管线）与 `run_follow_up()`（追问短路径，§5.10.2.1）；同时注册 `AgentCard`（§5.10.3）供 `protocol/registry` 使用。

#### 5.10.2.1 多轮追问与上下文延续（方式 B 关键设计）

目标：主 Agent 在同一次会话里多次委派 smart_case_match_agent（如“为什么选第 2 个”“把条件改成晋南再试”“这个例子的历史预警是什么”）时，不重复烧模型预算、不重跑无关步骤。

- **子 Agent 输入扩展**：`SmartCaseMatchRequest` 增加两个可选字段：
  - `previous_results: dict | None`——上一次委派的 `SmartCaseMatchResponse`（matched_cases + score_breakdown + key_references + forecast）；
  - `follow_up: str`——本次追问文本（如“为什么选第二个”“换成晋南再匹配一次”）。
- **执行分支**：
  - 命中“解释/为什么”类追问（对 `previous_results` 中已选个例提问，且没有新的灾种/区域/时间条件）→ 走**追问短路径** `run_follow_up()`：直接基于上次 `score_breakdown / key_references / historical_warnings` 组织回答，不执行 structured_recall / semantic_supplement / rank_and_select；
  - 出现新的结构化条件（改灾种/区域/时间/描述）→ 重新走 8 节点全管线，并把 `previous_results` 作为历史参考注入 `query_text`/系统提示，保证“再试一次”时上下文连续；
  - 两者都不满足 → 默认全管线。
- **判定方式**：优先确定性规则（新条件是否变化）；不确定时由子 Agent 的 `system_prompt` 引导（“有新的灾种/区域/日期条件才重跑，否则基于上次结果回答”）。
- **Langfuse**：每次委派仍是独立的子 span（`smart_case_match.follow_up`），挂在主 Agent 的 generation 下；`previous_results` 摘要（case_ids + 分数）写入 input，可追溯多轮链路。

#### 5.10.3 能力描述（AgentCard）与触发条件

新增 `smart_case_match/agent_card.py`：

```python
SMART_CASE_MATCH_AGENT_CARD = AgentCard(
    agent_id="smart_case_match_agent",
    display_name="相似个例匹配子 Agent",
    description="给定一个新灾害过程（灾种/区域/时间/实况/环流/强度描述），"
                "从历史个例库中选出相似度最高的 3 个相似个例，并输出匹配理由、"
                "逐例参考经验、关键差异、历史证据与跨个例综合预报提示。",
    capabilities=(
        "结构化召回（灾种/区域/时间三维）+ 候选内语义补充 + Rerank + LLM 近分微调",
        "固定返回 top3（相似度最高 3 个）",
        "逐例参考提炼（证据 chunk 绑定校验）与跨个例综合研判",
        "证据图片（对象存储预签名 URL）与历史预警",
        "自包含只读管线：内部直连 PG/Milvus/对象存储，不与其他子 Agent 通信",
    ),
    tools=("smart_case_match_search",),
    budget_hint=4,
    input_schema=(
        "process_name / start_date / end_date / disaster_types / affected_areas / "
        "observation_description / circulation_description / intensity_description / raw_query"
        " + previous_results(可选, 上次匹配结果) + follow_up(可选, 追问文本)"
    ),
    output_schema=(
        "matched_cases(≤3): [{rank, case_id, title, dates, disasters, regions, "
        "retrieval_score, score_breakdown, match_reasons, key_references, "
        "key_differences, similarities, historical_warnings, evidence_images}] + "
        "forecast_summary + forecast_tips + warnings"
    ),
    examples=(
        "正例：用户问“这次晋南强降水过程像历史上哪几次”“有没有类似 2025-07 的过程可参考”"
        "→ 调用 smart_case_match_agent",
        "反例：用户只问“2025 年 1 月有几次灾害”这类统计/计数问题 → 不调用，走 pg_count_cases",
    ),
)
```

注册：在 `backend/app/agents/__init__.py` 的 `register_cards(...)` 中追加 `SMART_CASE_MATCH_AGENT_CARD`（与 PG/Milvus/Object/Supervisor 四个卡片并列）；Deep Agents 侧在 `_PRODUCTION_SYSTEM_PROMPT` 的“子 Agent”清单补一行：

```text
- smart_case_match_agent：相似个例匹配。用户问“像历史上的哪次/有没有类似过程/相似个例参考”时委派；统计/计数问题不委派。
```

#### 5.10.4 数据流与职责边界（回答“直接通信还是经主 Agent”）

- **DB 访问**：smart_case_match 内部**直接**访问 PG（`find_cases/load_cases_by_ids`）、Milvus（`search_chunks/get_case_embedding`）、对象存储（`object_lookup_images`），不经主 Agent 中转——与 pg_agent/milvus_agent/object_agent 一致；
- **子 Agent 间通信**：smart_case_match **不与其他子 Agent 直接通信**——它不需要 pg_agent 的 case_ids（自己内部完成结构化召回），也不把结果喂给 milvus_agent/object_agent（自己内部完成语义补充与取图）。主 Agent 是唯一编排者；首次匹配**一次委派**即可拿到结果，后续追问由主 Agent **再次委派**（携带 `previous_results`/`follow_up`，§5.10.2.1），多轮调用都只发生在“主 Agent ↔ smart_case_match_agent”之间；
- **为什么这样设计**：
  1. 职责单一：smart_case_match 是端到端业务管线，拆成多个子 Agent 会让主 Agent 编排负担重、来回消息多；
  2. 预算可控：一次委派 = 一次工具调用预算；模型调用预算为 1 Embedding + 1 Rerank + 1 LLM 重排 + N 提炼 + 1 综合（`budget_hint=4`）；
  3. 可观测：整条管线挂在一个 Langfuse trace 下（§5.7），从主 Agent 的委派到内部 8 节点 span 全链路可见；
  4. 无循环依赖：子 Agent 之间若直接通信容易形成隐式依赖环；星型（主 Agent 编排）结构便于早停、降级与超时控制。
- **与 supervisor 确定性循环的关系**：supervisor 的“PG → Milvus → Object”串行升级链**不加入** smart_case_match（它不属于“检索→补充→取图”的证据收集链）；只有当问题命中“相似个例匹配”意图时才委派。supervisor 侧是否增加该意图路由，留作 Phase 2 决策（当前先接入 Deep Agents 主 Agent）。

---

## 6. 实施阶段

**Phase 1（核心，建议先做）——同步 search 打通 8 节点**：

1. 平移纯逻辑文件：`dimension_profiles.py / selection.py / llm_schemas.py / query_taxonomy 词表`；
2. 实现 `infrastructure/data_store.py`（`PgMilvusDataStore`）；
3. 实现 `matching/matching.py`（PG 版 structured_recall + Milvus 版 semantic_supplement + fuse）、`matching/semantic_rerank.py`、`matching/enrichment.py`；
4. 实现 `llm/llm_service.py`（DashScope chat function calling 封装）；
5. 实现 `workflow/graph.py + nodes.py`、`agent.py`、`router.py`（search + health），注册进 `create_app`；
6. 主 Agent 集成（方式 B）：新增 `agent_card.py` 并注册进 `protocol/registry`；Deep Agents 侧注册 `smart_case_match_search` 工具并新增 `smart_case_match_agent` 子 Agent spec（description 引用 AgentCard）+ 实现 `run_follow_up()` 追问短路径，更新 `_PRODUCTION_SYSTEM_PROMPT` 的“子 Agent”清单（§5.10）；
7. 单元测试 + 真实调用验证（含从主 Agent 触发一次委派 + 一次追问）+ Langfuse trace 检查 + 全量回归；
8. 更新本设计文档 → 实现与验证记录。

**Phase 2（可选）——自然语言 + SSE + 进度**：

1. `matching/natural_query.py`（自然语言 → `NaturalQueryOutput` → 并入 normalize_input）；
2. `router.py` 增加 `conversation/stream`（SSE 事件：accepted/parsed_query/stage/matched_cases/forecast/completed/error）与 `progress/{id}`；
3. 前端暂不做（无 src），SSE 用 curl/Postman 验证事件序列。

---

## 7. 明确不做（Scope 外）

- PDF 导出报告（旧分支多维检索报告的导出能力不在本次范围）；
- 前端页面（`pages/*.html` 不做，rebuild 无前端 src）；
- 会话持久化/多轮记忆（SSE 单轮）；
- 离线建库脚本（rebuild 已有构建管线，本次只做运行期只读匹配）；
- 把相似个例匹配加入 supervisor 的“PG → Milvus → Object”串行升级链（smart_case_match 是独立可委派子 Agent，不属于证据收集链，见 §5.10）；
- 本地 JSON 数据源兼容（彻底废弃 `LocalCaseDataStore` 路径）。
- 响应协议不包含 `audit` 字段（可观测性统一 Langfuse）；
- `top_n` 不支持配置（固定返回 top3）。

---

## 8. 风险与开放问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| R1 | rebuild PG 个例仅约 24 个，top3 也可能凑不满 | 结果偏少、多样性受限 | 保留“不足返回实际值 + warnings”；后续补充个例建库 |
| R2 | 多样性 key：PG 无 `source_pdf` | 同文档多个高度相似个例可能同时入选 | 用 `case_code` 前缀或 `source_file` 字段；需在建库阶段确认字段存在性 |
| R3 | Milvus chunk 是否覆盖全部个例正文 | 语义补充可能漏例 | `health()` 增加“每 case 平均 chunk 数”指标；不足时依赖纯结构化分 |
| R4 | PG 预警子表覆盖度 | 历史预警可能为空 | PG 优先 + chunk 正则兜底（§5.3 第 5 点） |
| R5 | `parse_query_intent` 与旧 `normalize_query` 抽取口径差异 | 查询画像可能不同 | Phase 1 用真实查询对比两者输出，必要时在 normalize 节点做字段级对齐 |
| R6 | 逐例提炼/综合的 function calling 在 qwen3 系列上的稳定性 | 协议解析失败率 | 保留 `called_repaired` 重试 + 规则降级；上线前压测观察 `reference_statuses` 分布 |
| R7 | Langfuse 双路线（A 路线 callback vs B 路线手动） | smart_case_match 不在 LangChain 图内，走 B 路线手动埋点 | 确保 `a_route_is_active()` 为 False 时 `chat()` 正常手动埋点；不叠加 `a_route_scope` |
| R8 | Langfuse 未启用（无 key）时节点状态无处落盘 | 排查困难 | `[SmartCaseMatch]` 日志兜底记录节点状态/耗时；`/health` 暴露 langfuse_enabled |

---

## 附录：关键文件索引

- 旧分支参照：`git show codex/evaluation-optimization:backend/app/agents/smart_case_match/README.md`（功能/评分/降级说明）及同目录全部源码；
- rebuild 可复用：
  - `backend/app/storage/postgres/query_repository.py`（find_cases / load_cases_by_ids / build_case_filter_sql / count_cases）
  - `backend/app/services/query/models.py`（QueryFilters / CaseEvidence / MetricEvidence / WarningEvidence / ChunkEvidence）
  - `backend/app/services/vector/hybrid.py`（MilvusHybridRetriever.search_chunks / search_cases / get_case_embedding）
  - `backend/app/services/model_client/embedding.py`、`rerank.py`、`chat.py`
  - `backend/app/services/query/intent.py`、`backend/app/domain/taxonomy.py`、`backend/app/domain/aliases.py`
  - `backend/app/agents/tools/object_tools.py`、`backend/app/services/query/evidence.py`、`backend/app/storage/postgres/image_repository.py`
  - `backend/app/core/langfuse.py`、`backend/app/main.py`、`backend/app/services/container.py`
- 本设计落地后应在 `DEV-DOC` 追加“实现与验证记录”，并更新本文件状态为“已实施”。


---

## 9. 实现与验证记录（2026-11-14）

### 9.1 落地范围

本设计已在 `codex/rebuild` 分支完整实施，核心代码位于 `backend/app/agents/smart_case_match/`：

- `schemas.py`：固定 `TOP_N=3`；响应不含 `audit`；支持 `previous_results + follow_up` 多轮追问短路径。
- `matching/`：`dimension_profiles.py` / `selection.py` / `query_taxonomy.py` 平移旧分支；`matching.py` 适配 PG/Milvus 语义；`semantic_rerank.py` 适配 `ChunkEvidence`；`enrichment.py` 适配对象存储图片 + PG 预警。
- `infrastructure/data_store.py`：`PgMilvusDataStore`（PG + Milvus + 对象存储只读适配）。
- `llm/`：`llm_service.py` 重写为基于 `DashScopeChatClient.chat(tools=...)` function calling；`llm_schemas.py` / `text_quality.py` 照搬旧分支严格协议。
- `workflow/`：`progress.py`、`graph.py`（8 节点）、`nodes.py`（去 audit、加 Langfuse 埋点）。
- `agent.py`：`run()` 全管线 + `run_follow_up()` 追问短路径 + `health()`。
- `router.py`：`/api/smart-case-match/search` + `/health`。
- 集成：`agent_card.py` 注册 AgentCard；`main.py` 注册路由；`agents/__init__.py` 注册卡片；`deep_agents_runtime.py` 注册 Deep Agents 子 Agent（方式 B：`smart_case_match_agent`，含 description/system_prompt/isolated 工具白名单），主 Agent 可通过委派调用并支持多轮追问。

### 9.2 关键适配决策

1. 数据源全部走 `PgMilvusDataStore`，无本地 JSON 依赖；数据库访问在子 Agent 内部直接完成，不经过主 Agent 中转。
2. LLM 统一走 `DashScopeChatClient` function calling，输出协议仍用旧分支严格 Pydantic 模型。
3. 可观测性统一走 Langfuse；响应协议不再包含 `audit`。
4. 固定返回 top3；多轮追问复用 `previous_results`，不重跑全管线。

### 9.3 测试与验证

新增单元测试目录 `backend/tests/unit/agents/smart_case_match/`，共 **55 个测试方法**（≥50 要求），按模块分布：

| 文件 | 数量 | 覆盖内容 |
|---|---|---|
| `test_normalize.py` | 6 | 输入标准化 / 灾种区域抽取 / 主次灾种 |
| `test_structured_recall.py` | 6 | 三维打分 / 准入 / 复合灾种 / 无条件兜底 |
| `test_selection.py` | 5 | LLM 微调 / 质量门槛 / 多样性 / top3 截断 |
| `test_semantic.py` | 5 | 语义分 / rerank 降级 |
| `test_nodes.py` | 6 | 8 节点状态 / Langfuse 埋点容错 |
| `test_data_store.py` | 4 | 数据源只读适配 / 日期转换 |
| `test_llm_service.py` | 4 | function calling / 协议修复 / 降级 |
| `test_agent.py` | 19 | 各种自然语言问法 + 追问 + 降级 |

**测试命令与结果：**

```text
# 相似个例匹配模块（55 个）
cd backend
python -m unittest discover -s tests/unit/agents/smart_case_match -t . -p "test_*.py"
Ran 55 tests ... OK

# 全量单元测试（296 个）
python -m unittest discover -s tests/unit -t . -p "test_*.py"
Ran 296 tests ... OK

# 全量测试目录（299 个，含集成）
python -m unittest discover -s tests -t . -p "test_*.py"
Ran 299 tests ... OK (skipped=3)
```

跳过 3 个为集成测试（builder/storage），因本地 PG/Milvus/MinIO/Langfuse 未启动而自动跳过；本地外部服务就绪后需单独回归。

### 9.4 测试期间发现并修复的真实 Bug

LangGraph 1.2.20 对 `StateGraph(dict)` 采用「节点返回即整包替换」语义：`normalize_input` 返回增量字段时会丢掉初始 state 中的 `run_id / request / deadline_monotonic`，导致第 2 个节点 `state["run_id"]` 抛 `KeyError`，整条管线必然失败（`agent.run()` 恒返回 failed）。修复：在 `workflow/graph.py` 显式声明 `SmartCaseMatchState(TypedDict, total=False)` state schema，节点只返回增量字段，其余键由 LangGraph 自动保留合并。

### 9.5 遗留说明

- `natural_query.py`（自然语言→结构化 LLM 解析）未在本期落地：rebuild 侧由主 Agent 规划 + 前端表单结构化参数替代，`normalize_query` 已内置关键词抽取兜底。
- SSE 流式接口（阶段二）按 §1.3 非目标暂缓，本期仅提供同步 `search` 接口。
