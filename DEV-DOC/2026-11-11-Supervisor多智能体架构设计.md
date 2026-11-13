# 2026-11-11 Supervisor 多智能体架构设计（运行期问答）

> 分支：`codex/rebuild`　参照基准：`codex/evaluation-optimization`（最新版）
> 状态：**已实现（codex/rebuild 落地）**，代码见 `backend/app/agents/`；小步验证记录见 `DEV-DOC/evaluation/03-supervisor-runtime-evaluation.md`
> 前置文档：
> - `DEV-DOC/2026-11-11-runtime-retrieval-and-qa.md`（当前运行期主链路）
> - `DEV-DOC/2026-11-11-rebuild-roadmap.md`（推进路线，对应其中的 D2/D3 工作包）
> - `DEV-DOC/evaluation/02-runtime-ragas-retrieval-evaluation.md`（100 题检索评测基线）

---

## 0. 一句话结论

把当前"确定性规则路由 + 单轮 RAG"升级为 **双层 ReAct 的 Supervisor 多智能体架构**：

- **主 Agent（Supervisor）** 负责调度，本身也是一个 ReAct 循环：`Thought（评估证据、决定下一步）→ Action（调度某个子 Agent 或判定或合成）→ Observation（读取子 Agent 结果、更新证据包）`；
- **三个存储子 Agent（PostgreSQL / Milvus / 对象存储）** 各自也是一个 ReAct 循环：`Thought（判断能否回答子任务）→ Action（function calling 调用工具）→ Observation（读取工具返回）→ 反思（不足则从策略菜单重写后再次调用）`；
- **成本策略**：默认**串行升级**（先 PG，不足再 Milvus），不在一开始同时启动多个子 Agent；任一子 Agent 返回"证据充分"即**早停**，取消其他未完成路径；预算内才允许并行竞争；
- **协议化**：主 Agent 与子 Agent 之间走 **A2A（Agent-to-Agent）任务/结果消息**，每个子 Agent 有标准能力描述（AgentCard）；
- **工具可靠性**：子 Agent 的工具调用走 **Function Calling**，用 **Pydantic Schema + 契约枚举 + Few-shot 示例 + 失败重试** 保证调用准确；
- **Harness 底座**：推荐采用 LangChain 生态的 **Deep Agents（`deepagents`）** 作为开箱即用的企业级 harness（子 Agent 委派、上下文管理、预算/取消、LangSmith 可观测），在其上注册本项目存储工具与子 Agent；简单问题仍走确定性快速路径，控制成本。

---

## 1. 背景与问题

### 1.1 现状：单轮确定性管线

当前运行期链路（`services/query/`）是确定性规则路由 + 单轮检索：

```text
用户问题 → 规则意图解析 → 路由（structured_cases / hybrid / similar_cases）
  → 一次性检索（PG 或 Milvus）→ 拼上下文 → LLM 单轮回答 → 引用校验
```

问题：检索是一次性的、不可回退。第一轮结果不足时没有"再检索"能力，LLM 只能基于残缺上下文拒答或答错。

### 1.2 典型案例：为什么必须升级

**问题**：`2025年7月28日山西哪个市温度最高，最高为多少`

**实测根因链**（已在主线程核实）：

1. 意图规则漏识别：`温度最高` 匹配不到指标名 `最高气温`（temp_max）；`高温` 未被识别为灾种；`山西` 单字不匹配省别名 → 只剩 year+日期过滤；
2. PG 按日期命中两个个例：`2025-07-04`（7月28日强对流，含降水指标）+ `2025-07-06`（7月28-31日高温）→ 答案出现无关"降水"；
3. `metric_summary()` 压缩指标时丢弃 `location / occurred_on / stat_count / source_text`，PG 里明明有 `location=永济蒲津渡`，但 LLM 看不到；
4. `structured_cases` 路由不调用 Milvus（`chunks=0`），而 Milvus 的 `weather_facts` 文本块**完整包含**"最大值出现在永济蒲津渡"原文；
5. 额外数据质量问题：`case_metric_value.occurred_on` 全部为 **2023** 年（应为 2025）。

结论：单轮确定性管线无法覆盖"第一轮检索不充分 → 需要基于结果做第二轮检索"的场景。**这不是模型能力问题，是链路缺少双层 ReAct 循环。**

### 1.3 为什么是双层 ReAct 的 Supervisor 架构

- 企业级问答必然遇到"第一轮检索不足"的情况，不能因噎废食；
- 完整开放 ReAct（LLM 自由选工具、无限循环）延迟/成本不可控；
- 本项目的动作空间很小：只有 PG 结构化过滤、Milvus 向量检索、对象存储取图三种动作；
- 因此采用 **双层 ReAct + 硬预算**：外层主 Agent 管调度，内层子 Agent 管工具，两层的循环次数都由 `AgentBudget` 硬控。

---

## 2. 双层 ReAct 架构总览

### 2.1 双层 ReAct 概念

```text
第 1 层：主 Agent（Supervisor）ReAct —— 调度级
  Thought   评估当前证据是否足以回答；决定下一步调度哪个子 Agent / 是否早停 / 是否合成
  Action    调度子 Agent（发送 A2A 任务消息）、或判定、或进入合成
  Observation 读取子 Agent 返回的结构化结果，更新证据包 state

第 2 层：子 Agent ReAct —— 工具级（PG / Milvus / Object 各一个）
  Thought   判断子任务能否被当前证据满足
  Action    function calling 调用确定性工具（pg_find_cases / milvus_search_chunks / object_presign ...）
  Observation 读取工具返回（结构化证据）
  反思      不足 → 从固定策略菜单选一个（同义改写 / 槽位补全 / 时间放宽 / 区域展开）
            → 规则校验 → 重写 → 再次调用工具（≤2 轮）
  终止      满足子任务 or 预算耗尽 → 封装为 A2A 结果消息返回主 Agent
```

两层共享同一个 `AgentBudget`（子 Agent 消耗从预算扣除），保证总调用数、token、时长都有硬上限。

### 2.2 架构图

```text
用户问题
   │
   ▼
┌──────────────────────────────────────────────────────┐
│ 主 Agent（Supervisor）ReAct 循环                       │
│  · Thought：证据判定 / 下一步调度决策                   │
│  · Action ：调度子 Agent / 早停 / 合成                  │
│  · Observation：读取 A2A 结果消息，更新证据包           │
│  · 持有 AgentBudget + deadline                        │
└───────────────┬──────────────────────────────────────┘
                │ A2A 任务/结果消息（串行升级，预算内并行竞争）
    ┌───────────┼───────────────┐
    ▼           ▼               ▼
┌─────────┐ ┌─────────┐ ┌──────────────┐
│ PG Agent│ │Milvus   │ │ Object Agent │
│ 内部ReAct│ │ Agent   │ │ 工具执行器     │
│ +工具调用│ │ 内部ReAct│ │ SeaweedFS     │
└─────────┘ └─────────┘ └──────────────┘
    │           │               │
 PostgreSQL   Milvus         MinIO/SeaweedFS
（业务事实权威） （相关性召回）    （对象存储）
```

### 2.3 子 Agent 形态定义

| 形态 | 是否带 LLM / ReAct | 适用 | 本项目选择 |
|---|---|---|---|
| 工具执行器（tool/worker） | 否，纯确定性 | 对象存储 | ✅ Object Agent（无 ReAct） |
| 策略型子 Agent（semi-autonomous） | 是，内部 ReAct（≤2 轮） | PG、Milvus | ✅ PG / Milvus Agent |
| 全自主 Agent（多轮自由循环） | 多轮 LLM | —— | ❌ 不使用 |

**关键原则**：检索执行永远是确定性函数（复用现有 repository / retriever），LLM 只花在"判断 / 反思 / 重写策略选择"上。

---

## 3. 现状盘点与可复用资产

### 3.1 rebuild 现有接口（封装基础，不动实现）

| 库 | 现有只读接口 | 文件 |
|---|---|---|
| PostgreSQL | `find_cases(settings, filters, limit)`、`load_cases_by_ids(settings, case_ids)` | `storage/postgres/query_repository.py` |
| PostgreSQL | `find_images_for_cases(settings, case_ids, disasters, max_images)` | `storage/postgres/image_repository.py` |
| Milvus | `MilvusHybridRetriever.search_chunks(question, embedding, case_ids, top_k)`、`search_cases`、`get_case_embedding` | `services/vector/hybrid.py` |
| 对象存储 | `presigned_get_url(settings, bucket, object_key)` | `storage/minio/objects.py` |
| 模型 | `DashScopeChatClient` / `EmbeddingClient` / `RerankClient` | `services/model_client/` |
| 证据模型 | `CaseEvidence / ChunkEvidence / ImageEvidence / MetricEvidence` | `services/query/models.py` |

### 3.2 旧分支（codex/evaluation-optimization）可复用骨架

| 资产 | 位置 | 复用什么 |
|---|---|---|
| Agent 预算与终止 | `agents/unified_chat/orchestration_models.py` | `AgentBudget`、`TerminationReason`、`ExecutionContext.deadline`、`BudgetTermination`、`SubtaskExecutionState` |
| 性能计时 | `agents/unified_chat/performance.py` | `PerformanceTrace` 各阶段毫秒 |
| 意图融合 + 缓存 + 契约 | `agents/query_intent/agent.py` | 规则+LLM 融合、模型缓存（LRU）、`METRIC_CONTRACT_VALUES` 指标契约、意图审计 |
| 编排骨架 | `agents/orchestrator/orchestrator.py` | 意图→计划→执行→审查流程、`metric_data_guard` 条件升级边 |
| 最终审查 | `agents/reviewer/final_reviewer.py` | 规则审查 + LLM 辅助审查 + 归一化重试 |
| 图编排范式 | `agents/smart_case_match/workflow/graph.py` | LangGraph StateGraph 拓扑 |

---

## 4. 主 Agent（Supervisor）ReAct 调度设计

### 4.1 主 Agent 的 ReAct 循环

主 Agent 不亲自检索，它的三个动作是：**调度子 Agent、证据判定、终止/合成**。

```text
循环体（受 AgentBudget 约束，max_steps ≈ 4）：
  1. Thought：根据证据包 state 判断——
       · 证据已充分 → 终止循环，进入合成；
       · 证据不足且预算未超 → 决定下一步调度哪个子 Agent（默认顺序：PG → Milvus → Object）；
       · 子 Agent 返回 insufficient / failed → 决定重试、换 Agent 或降级。
  2. Action：调度子 Agent（发送 A2A 任务消息）；或判定 evidence_sufficient；或进入合成。
  3. Observation：读取子 Agent 的 A2A 结果消息，把 evidence / reflection / stats 写入 state。
  4. 回到 1，直到 evidence_sufficient 或预算耗尽。
```

**关键**：主 Agent 的"思考"是受控的单次决策调用（小模型或规则），不是每轮都长篇推理；调度顺序由 `调度策略` 决定（默认 PG 优先），LLM 只在边界情况（两个子 Agent 都可能有用时）参与决策。

### 4.2 证据包（共享状态）

```text
state = {
  question, slots,                 # 原始问题 + 解析槽位
  cases: [...], chunks: [...],     # PG 事实 + Milvus 原文
  images: [...],                   # 对象存储 URL
  evidence_sufficient: bool,       # 早停标志（规则判定）
  llm_calls, tokens, elapsed_ms,   # 预算计数
  warnings, termination_reason,    # 降级/终止原因
  agent_runs: [...],               # 每轮调度记录（审计）
}
```

### 4.3 典型流程走查

**例 1：`2025年7月高温多少度`（简单数值，PG 即可回答）**

```text
1. 主 Agent：意图/槽位解析 → slots={disaster:高温, metric:temp_max, year:2025}
2. Thought：结构化数值问题，成本优先 → 调度 PG Agent
3. Action：A2A 任务 → PG Agent
4. PG Agent 内部 ReAct：
     Thought：查询最高气温
     Action : pg_find_cases(disasters=[高温], year=2025, metrics=[temp_max])
     Observation：命中 2025-07-06；metrics=[46.8(介休樊王), 42.9(襄汾邓庄), 42.2(永济蒲津渡)]
     Thought：数值已足够回答"多少度" → evidence_sufficient=True
   返回 A2A 结果：{status: completed, evidence: {...}}
5. 主 Agent Observation：PG 足够 → 早停（不调 Milvus，省成本）
6. 合成：最高气温 46.8℃（介休樊王）等
```

**例 2：`2025年7月28日山西哪个市温度最高`（需要原文佐证，升级到 Milvus）**

```text
1. 主 Agent：意图/槽位解析 → slots={year:2025, date:7-28, location_question:true}
2. Thought：含地点问句 → 调度 PG Agent
3. Action：A2A 任务 → PG Agent
4. PG Agent 内部 ReAct：
     Action : pg_find_cases(disasters=[], year=2025, start_date=2025-07-28, ...)
     Observation：命中 2025-07-04（强对流）+ 2025-07-06（高温）；metrics 含 location
     Thought：数值 + location 有了，但"哪个市温度最高"需要极值站点原文佐证
              （weather_facts 原文"最大值出现在永济蒲津渡"更权威）
     Action : 反思 → 策略"需要原文站点细节" → 重写 → 再次查询 PG（无更细站点文本）→ 仍不足
   返回 A2A 结果：{status: insufficient, evidence, reflection:"PG 无原文站点细节",
                  suggested_next: "milvus_agent"}
5. 主 Agent Observation：PG 不足 → Thought：需要原文细节 → 调度 Milvus Agent（带 case_ids 白名单）
6. Action：A2A 任务 → Milvus Agent（case_ids=[2025-07-06], embedding, top_k）
7. Milvus Agent 内部 ReAct：
     Action : milvus_search_chunks(question, embedding, case_ids=[2025-07-06], top_k=5)
     Observation：命中 weather_facts chunk："最大值出现在永济蒲津渡"、"介休樊王 46.8"
     Thought：原文证据充分 → evidence_sufficient=True
   返回 A2A 结果：{status: completed, chunks: [...]}
8. 主 Agent Observation：Milvus 足够 → 早停（终止另一路）
9. 合成：P 块（结构化，含 location）+ C 块（原文）→
    "最高 42.2℃ 出现在永济蒲津渡（7月30日08时-31日08时）；过程最高 46.8℃ 出现在介休樊王"
```

### 4.4 成本策略：串行升级 + 预算内并行竞争 + 早停

- **默认串行升级**（用户明确要求，成本优先）：一次只启动一个子 Agent，顺序固定 `PG → Milvus → Object`；只有前一个 `insufficient` 才升级下一个；
- **预算内并行竞争（可选）**：当问题同时需要"结构化统计 + 原文细节"（如 `location_question` 且 `metric` 明确），且预算充足（如 `max_model_calls` 剩余 ≥ 2）时，才允许 PG 与 Milvus 并行（`asyncio.gather` + deadline），任一返回 `evidence_sufficient=True` 即 `cancel` 另一路；
- **早停**：`evidence_sufficient` 成立 → 立即终止循环，取消未完成子任务。

### 4.5 早停判定（写死规则，不靠 LLM 拍脑袋）

```text
evidence_sufficient =
   有命中
   ∧ 置信度 ≥ 阈值
   ∧ 覆盖问题关键槽位（时间 / 灾种 / 地点 / 指标）
   ∧ （地点问句时）指标含 location 或存在原文佐证
```

---

## 5. 三个存储子 Agent 设计（内部 ReAct）

### 5.1 PG Agent（策略型，内部 ReAct ≤2 轮）

- **职责**：结构化检索个例、装载权威事实，判断"结构化证据是否足以回答子任务"。
- **确定性工具**：`pg_find_cases`、`pg_load_cases_by_ids`（不改实现）。
- **内部策略**（规则为主，LLM 仅选策略）：
  - 槽位补全：`温度最高/哪里最热/哪个市` → `temp_max`；`高温` → 灾种；`山西` → 省别名；`哪个市/哪里/哪个站` → 地点问句标记；
  - 时间放宽：单日 `7月28日` → 过程窗口 `7月28-31日`（配合 `occurred_on` 年份修复）；
  - 反思重写策略菜单：`同义改写 / 槽位补全 / 时间放宽 / 区域展开`，每轮选 1 个，规则校验后重写；
- **输出**：A2A 结果消息 `{cases, metrics(含 location), evidence_sufficient, reflection, suggested_next, warnings}`。

### 5.2 Milvus Agent（策略型，内部 ReAct ≤2 轮）

- **职责**：文本块混合检索，提供原文细节（如"最大值出现在永济蒲津渡"）。
- **确定性工具**：`milvus_search_chunks`（dense COSINE + sparse BM25 + RRF）、`milvus_search_cases`、`milvus_get_case_embedding`。
- **内部策略**：
  - **白名单过滤**：接受主 Agent 传入的 PG `case_ids`，只在这些个例的 chunk 内检索（两阶段检索核心）；
  - 无白名单时全库检索（开放文本问题）；
  - `top_k` / rerank 参数按问题类型调整；
  - 反思重写：不足时改写查询文本（如补灾种词、补年份）后重试。
- **输出**：`{chunks(含原文), scores, evidence_sufficient, reflection, warnings}`。

### 5.3 Object Agent（工具执行器，无 ReAct）

- **职责**：图件证据装配（最后一步，不参与反思循环）。
- **确定性工具**：`find_images_for_cases`（PG 元数据）+ `object_presign_url`（SeaweedFS）。
- **内部策略**（纯规则）：按 case_id / 灾种 / image_type / 图注筛选，`max_images` 截断。
- **输出**：`{images:[{image_id, case_id, image_type, caption, url}]}`。

### 5.4 三库关联与证据链

```text
Milvus chunk.case_id ──► PG case_record.case_id（权威事实 + 指标 location）
PG image_metadata(bucket, object_key) ──► SeaweedFS 对象（预签名 URL）
```

- **PostgreSQL = 业务事实权威**（灾种/区域/指标/预警）；
- **Milvus = 相关性召回**（不保存唯一业务事实）；
- **对象存储 = 只存对象**（元数据在 PG）。

---

## 6. A2A（Agent-to-Agent）协议

### 6.1 范围与边界

- 本项目是**进程内 A2A**：主 Agent 与子 Agent 通过内存消息协议交互，不引入跨进程/跨组织 A2A 传输（不接 Google A2A 传输层）；
- 但**语义按 A2A 建模**：AgentCard（能力描述）、Task（任务）、Message（结果），便于将来扩展为跨进程或多实例。

### 6.2 子 Agent 注册表与能力描述（AgentCard）

每个子 Agent 注册一张 AgentCard，主 Agent 据此做调度决策：

```json
{
  "agent_id": "pg_agent",
  "display_name": "PostgreSQL 结构化检索子 Agent",
  "description": "按灾种/区域/时间/指标结构化过滤个例并装载权威事实。" 
                 "适用于统计、汇总、数值类问题（如：XX过程最大降水量是多少）；"
                 "不擅长解释成因、环流等开放文本问题（应交给 milvus_agent）。",
  "tools": ["pg_find_cases", "pg_load_cases_by_ids"],
  "input_schema": {"$ref": "PgTaskInput"},
  "output_schema": {"$ref": "PgTaskResult"},
  "budget_hint": {"max_model_calls": 2, "max_steps": 3},
  "read_only": true
}
```

描述规范（description 要写清楚）：
- 能力边界：能回答什么、不能回答什么（防止主 Agent 错误调度）；
- 适用示例：给 1~2 个典型问题样例；
- 工具列表：暴露的工具名称；
- 输入/输出 schema：可校验；
- 预算提示：该子 Agent 的默认消耗上限。

### 6.3 任务消息 / 结果消息

```json
任务消息（主 Agent → 子 Agent）：
{
  "task_id": "t-001",
  "agent_id": "pg_agent",
  "instruction": "查询 2025 年 7 月高温个例的最高气温指标",
  "context": {"slots": {"disasters": ["高温"], "year": 2025, "metrics": ["temp_max"]},
              "parent_evidence": {"case_ids": null}},
  "budget": {"max_model_calls": 2, "max_steps": 3, "deadline": "2026-11-11T15:05:00+08:00"}
}

结果消息（子 Agent → 主 Agent）：
{
  "task_id": "t-001",
  "agent_id": "pg_agent",
  "status": "completed | insufficient | failed | budget_exceeded",
  "evidence": {"cases": [...], "metrics": [...]},
  "reflection": "结构化指标已返回但缺少原文站点细节，无法单独回答地点问句",
  "suggested_next": "milvus_agent",
  "stats": {"model_calls": 1, "tool_calls": 2, "elapsed_ms": 320}
}
```

### 6.4 错误处理

| 错误 | 子 Agent 返回 | 主 Agent 处置 |
|---|---|---|
| 工具参数校验失败 | `failed(validation_error, 详情)` | 重试子 Agent 或降级 |
| 工具执行异常 | `failed(tool_failed, reason)` | 换 Agent / 降级确定性管线 |
| 预算超限 | `budget_exceeded(termination_reason)` | 记录并降级 |
| 子任务无法满足 | `insufficient(reflection, suggested_next)` | 按 suggested_next 升级 |

---

## 7. Function Calling 设计（子 Agent 工具调用可靠性）

### 7.1 工具定义规范（OpenAI 兼容 function calling）

每个工具用标准 `tools` 数组声明，参数用 JSON Schema（由 Pydantic 生成）：

```json
{
  "type": "function",
  "function": {
    "name": "pg_find_cases",
    "description": "按灾种/区域/年份/日期/指标阈值过滤 PostgreSQL 个例表。" 
                   "适合统计、汇总、数值类问题。参数必须使用契约枚举，"
                   "不要自行发明指标名或灾种名。",
    "parameters": {
      "type": "object",
      "properties": {
        "disasters": {
          "type": "array", "items": {"enum": ["高温", "暴雨", "雷暴大风", "..."]},
          "description": "标准灾种，取自 DISASTER_CONTRACT"
        },
        "regions": {
          "type": "array", "items": {"type": "string"},
          "description": "区域或别名，如 山西/晋北/运城"
        },
        "year": {"type": "integer", "description": "四位数年份，如 2025"},
        "start_date": {"type": "string", "format": "date", "description": "起始日期 YYYY-MM-DD"},
        "end_date": {"type": "string", "format": "date"},
        "metrics": {
          "type": "array",
          "items": {"enum": ["temp_max", "precipitation_total_max", "wind_gust_max_speed", "..."]},
          "description": "指标契约枚举，取自 METRIC_CONTRACT"
        }
      },
      "required": []
    }
  }
}
```

### 7.2 工具描述规范（description 怎么写好）

每个工具 description 必须包含：
1. **功能**：一句话说明做什么；
2. **适用场景**：何时该用（正例）；
3. **不适用场景**：何时不该用（反例，防止误调用）；
4. **参数约束**：枚举来源、格式要求（日期、范围）；
5. **返回值**：返回什么结构、是否含 location 等关键字段。

示例（Milvus 工具）：
```text
name: milvus_search_chunks
description: >
  在文本块向量库中做稠密+稀疏混合检索（RRF 融合）。
  适用：需要原文细节/站点/成因/环流表述的问题（如"最大值出现在哪里"）。
  不适用：只需要统计数字的问题（应先用 pg_find_cases）。
  参数 case_ids 为 PostgreSQL 已定位的个例白名单，可显著提升精度。
  返回 chunk 列表，含 title/text/score/case_id。
```

### 7.3 Pydantic 参数 Schema 与校验

- 用 Pydantic model 定义每个工具的参数（复用现有 `QueryFilters` / `MetricFilter` / `MetricEvidence`）；
- 模型调用工具后，执行器**先校验参数**（类型、枚举、日期格式、值范围），通过才执行；
- 校验失败 → 把可读错误返回给模型（"参数 metrics 中的值 X 不在契约枚举内，请从 [temp_max, ...] 选择"）→ 模型修正后重调（受预算限制，≤2 次）。

### 7.4 Few-shot 示例（保证调用准确）

在子 Agent 的 system prompt 里附带 2~3 个正例 + 1 个反例：

```text
示例 1：问题"2025年7月高温多少度"
  → 调用 pg_find_cases({"disasters":["高温"], "year":2025, "metrics":["temp_max"]})
示例 2：问题"最大值出现在哪个站"
  → 调用 milvus_search_chunks({"question": "...", "case_ids":["<pg 命中>"], "top_k":5})
反例：问题"7月高温多少度" → 禁止调用 milvus_search_chunks（无原文需求，浪费成本）
```

### 7.5 契约枚举（模型只能选，不能造）

| 契约 | 内容 | 来源 |
|---|---|---|
| `METRIC_CONTRACT` | `temp_max` / `precipitation_total_max` / `wind_gust_max_speed` … | `domain/taxonomy.py`（对齐旧分支 `METRIC_CONTRACT_VALUES`） |
| `DISASTER_CONTRACT` | 高温/暴雨/雷暴大风… 17 个标准灾种 | `domain/taxonomy.py` |
| `REGION_CONTRACT` | 11 市 + 区域别名（晋北/山西中部…） | `domain/taxonomy.py` |

### 7.6 工具调用失败处理与重试

- **参数校验失败**：返回校验错误给模型 → 模型修正重调（≤2 次，计入预算）；
- **工具执行异常**：`status=tool_failed` → 上报主 Agent → 主 Agent 决定重试/换 Agent/降级；
- **超时**：`step_timeout` 触发 → 终止该子任务 → 主 Agent 降级；
- 所有失败都写入 `agent_runs` 审计。

---

## 8. 预算与成本控制机制

### 8.1 预算参数表（企业级参考值）

| 参数 | 参考值 | 说明 |
|---|---:|---|
| `max_steps` | 4 | 主 Agent 循环最大轮数 |
| `max_model_calls` | 5 | LLM 调用上限（意图 1 + 判定/反思 ≤2 + 合成 1 + 审查 1） |
| `token_budget` | 按问题分级：结构化 20k / 复杂复盘 50k | 超出即终止 |
| `max_seconds` | 60 | 全请求截止时间（deadline） |
| `step_timeout_seconds` | 15~20 | 单步（含模型调用）超时 |
| `allowed_tools` | 4 个只读工具 | PG 检索 / Milvus 检索 / 图件 / 相似个例 |
| `子 Agent 预算提示` | PG: 2 calls / Milvus: 2 calls | AgentCard.budget_hint |

### 8.2 终止理由（沿用旧分支枚举）

`completed / timeout / cancelled_by_client / step_budget_exceeded / model_call_budget_exceeded / token_budget_exceeded / tool_not_allowed / tool_failed`，写入响应与审计。

### 8.3 模型分级

| 用途 | 模型 | 说明 |
|---|---|---|
| 意图解析 / 证据判定 / 反思 | 便宜快的小模型或纯规则 | 能规则就规则 |
| 最终答案合成 | 主对话模型 | 唯一必用的"大模型"调用 |

### 8.4 缓存

意图结果、重写结果、检索结果按问题 hash 缓存（LRU），重复问题零成本。

### 8.5 降级链

任一子 Agent 超时/失败 → Supervisor 记录 `termination_reason` → 回退当前确定性单轮管线（现状路线），**服务不挂**。Agent 循环是增值层，不是必选项。

---

## 9. 接口契约（汇总）

```text
PG Agent:
  input:  {question, slots:{disasters,regions,year,dates,metrics}, budget}
  output: {cases:[{case_id,case_code,title,dates,disasters,regions,
                   metrics:[{name,value,location,occurred_on,stat_count,source_text}]}],
           evidence_sufficient, reflection, suggested_next, warnings}

Milvus Agent:
  input:  {question, embedding, case_ids(白名单|None), top_k, budget}
  output: {chunks:[{chunk_id,case_id,case_code,chunk_type,title,text,score}],
           evidence_sufficient, reflection, warnings}

Object Agent:
  input:  {case_ids, disasters, image_type?, max_images}
  output: {images:[{image_id,case_id,image_type,caption,url}]}
```

契约直接对应现有 `CaseEvidence / ChunkEvidence / ImageEvidence` 数据模型，不新造数据结构，只做分层。

---

## 10. 可观测性与审计

- 每个子 Agent 上报 `SubtaskExecutionState`（subtask_id / status / model_calls / tool_calls / elapsed_ms）；
- 主 Agent 汇总 `agent_runs[]`（每轮 Thought/Action/Observation、状态、reason）、`llm_calls`、`tokens`、`termination_reason` 进响应与审计日志；
- 若采用 Deep Agents + LangSmith：自动获得 tracing / evaluation / monitoring，可作为企业级可观测底座；
- 上线后用 p95 延迟和成本报表调预算，而不是拍脑袋。

---

## 11. 配套改造（修复本轮暴露的问题）

### 11.1 `metric_summary` 保留 location（丢字段根因修复）

当前 `qa_evidence.metric_summary()` 只输出 `指标名=数值`，丢弃 `location / occurred_on / stat_count / source_text`。修复方向：

- 方案 A（最小）：`最高气温=46.8℃（介休樊王，7月29日）`；
- 方案 B（按问题类型）：含地点问句时指标全字段展开，一般问题用压缩版；
- 方案 C（双通道互补，推荐）：P 块保持结构化概览，地点/原文细节交给 Milvus C 块。

### 11.2 意图槽位补全

`温度最高/最高气温/最高温度/哪里最热/哪个市` → `temp_max`；`高温` → 灾种；`山西` → 省别名；`哪个市/哪里/哪个站` → 地点问句标记（升级 Milvus 的信号）。

### 11.3 `occurred_on` 年份修复（构建期）

`case_metric_value.occurred_on` 全部为 2023（应为 2025），构建期用个例年份回填指标日期。

---

## 12. Harness 选型：Deep Agents（deepagents）

### 12.1 Deep Agents 是什么

**Deep Agents（PyPI `deepagents`，LangChain 生态）** 是一个**开箱即用的企业级 agent harness**，构建在 LangGraph/LangChain 之上，核心能力：

- **Sub-agents**：内置 `task` 工具，主 Agent 可派生临时子 Agent（隔离或 fork 上下文；同步/异步两种）；
- **上下文管理**：长线程摘要、工具输出 offload、prompt caching（Anthropic/Bedrock 自动生效，降本）；
- **工具**：自带函数或任意 MCP server（可注册我们的存储工具）；
- **生产级运行时**：LangGraph（streaming、persistence、checkpointing）+ LangSmith（tracing、evaluation、monitoring）；
- **Human-in-the-loop**：工具调用前可审批/编辑/拒绝；
- **模型无关**：任何支持 tool calling 的 LLM。

这正好覆盖我们需要的：**子 Agent 委派、预算/取消、上下文管理、可观测、降级**。

### 12.2 Deep Agents 与本项目的关系

- 我们的"存储检索子 Agent"不是 Deep Agents 内置的 filesystem/REPL 类型，而是**业务工具型子 Agent**：用 `tools` 注册 `pg_find_cases` / `milvus_search_chunks` / `object_presign_url`，用 sub-agent（`task` 工具）实现 PG/Milvus 子 Agent 的隔离执行；
- 双层 ReAct 的编排逻辑（串行升级、早停、A2A 消息）可以**在 Deep Agents harness 之上用自定义工具/子 Agent 实现**，也可以保留轻量自研编排；
- **确定性快速路径**：简单问题（纯统计/纯数值）不进入 agent 循环，直接走现有单轮管线——这是成本控制的第一道闸门，与是否用 Deep Agents 无关。

### 12.3 选型建议

| 方案 | 优点 | 缺点 | 建议 |
|---|---|---|---|
| A. 自研轻量 harness | 无第三方依赖、完全可控、可测、无 lock-in | 生产级能力（checkpointing、HITL、tracing）要自己造 | 若追求最小依赖可选 |
| B. **Deep Agents（推荐）** | 开箱即用：sub-agents/上下文管理/预算/可观测/LangSmith；企业级友好 | 引入 LangChain/LangGraph 依赖；通用 harness 需适配业务工具 | **首推**，企业级开发更友好 |
| C. 直接 LangGraph | 旧分支已用，图编排成熟 | 无 sub-agents/上下文管理开箱能力，要自己写循环 | 作为 B 的底层，不单独选 |

**结论**：推荐 **方案 B（Deep Agents 作为 harness 底座）**，在其上注册本项目的存储工具与三个子 Agent；同时保留确定性快速路径与自研 A2A 编排层（若 Deep Agents 的子 Agent 委派模型不完全匹配"串行升级+早停"语义，可混合：用 Deep Agents 做运行时，用轻量编排层控制调度顺序与预算）。落地时先做 PoC（一个工具 + 一个子 Agent）验证延迟与成本，再全量接入。

---

## 13. 落地步骤与验收

| 步骤 | 内容 | 验收 |
|---|---|---|
| S1 | 意图槽位补全 + `metric_summary` 保留 location | 复测"2025年7月28日山西哪个市温度最高"能答出"永济蒲津渡 42.2℃" |
| S2 | 工具契约化：Pydantic schema + 枚举 + few-shot | 工具参数校验单测通过，非法参数返回可读错误 |
| S3 | 迁移旧分支预算骨架（AgentBudget/TerminationReason/SubtaskExecutionState） | 单测覆盖预算超限终止 |
| S4 | 三个子 Agent 封装（A2A 任务/结果消息 + 内部 ReAct） | 单元测试 + 接口契约校验 |
| S5 | 主 Agent ReAct 调度：串行升级 + 早停 + 降级 | 复现案例走完整链路，`evidence_sufficient` 生效 |
| S6 | Deep Agents harness PoC（1 工具 + 1 子 Agent） | 延迟/成本可测，LangSmith trace 可查 |
| S7 | 100 题 RAGAS 回归 + 新增"地点问句/拒答"黄金集 | 不劣于当前基线（Hit@1=0.86, MRR=0.93） |

---

## 14. 风险与边界（不做的事）

- **写操作隔离**：`put_bytes / delete_prefix` 等写方法绝不允许进入运行期子 Agent 工具白名单（只读）；
- 不做开放 ReAct（LLM 自由选工具、无限循环）；
- 不把 Milvus 当业务事实权威（PG 为准）；
- 不引入额外消息队列 / 微服务集群（沿用单进程多 Agent）；
- 不重写旧分支"无外部调用方"的兼容链路；
- Deep Agents 引入需评估依赖体积与 Python 版本兼容（LangChain/LangGraph），PoC 先行。

---

## 15. 附录：与 roadmap 衔接

本文对应 `DEV-DOC/2026-11-11-rebuild-roadmap.md` 阶段 D 的：

- **D2 Agent 预算与取消**：每轮预算、工具白名单、超时与取消（本文 §4、§8）；
- **D3 可观测性**：Trace / 指标 / 结构化日志（本文 §10，Deep Agents + LangSmith）；
- 并扩展 D2 为"Supervisor + 三存储子 Agent"的完整多智能体编排。

---

## 16. 实现状态追踪（2026-11-11）

> 本节记录设计落地后的实际状态，与上文 S1-S7 一一对应。

| 步骤 | 落地情况 | 验证 |
|---|---|---|
| S1 意图槽位补全 + metric_summary 保留 location | ✅ 已实现：`domain/aliases.py` 共享别名；`services/query/qa_evidence.py` 保留 location/occurred_on/stat_count/source_text | 真实复测"2025年7月28日山西哪个市温度最高"答出"晋中市 46.8℃（介休樊王）" |
| S2 工具契约化 | ✅ 已实现：`agents/tools/schemas.py`（Pydantic 参数契约 + 枚举）+ `pg_tools/milvus_tools/object_tools` | 工具契约校验单测通过 |
| S3 预算骨架 | ✅ 已实现：`agents/supervisor/budget.py`（AgentBudget + 终止理由） | 预算超限终止单测通过 |
| S4 三个子 Agent | ✅ 已实现：`pg_agent/milvus_agent/object_agent` + A2A AgentCard + `protocol/` 注册表 | 子 Agent 单测 + 接口契约校验通过 |
| S5 主 Agent ReAct 调度 | ✅ 已实现：`supervisor/agent.py`（快速路径→PG→Milvus→Object→合成→降级，证据判定见 `evidence.py`） | 真实端到端复测通过（见 03 文档） |
| S6 Deep Agents harness PoC | ✅ 已完成：`DashScopeChatModel` 补齐 `bind_tools` + tool_calls；`build_deep_agent` 全链路 invoke 跑通（工具调用循环 + 契约校验 + 模型反思重试） | 真实 invoke：问题→pg_find_cases（契约拒绝 max_temperature）→重试 temp_max→回答“晋中介休樊王 46.8℃” |
| S7 100 题 RAGAS 回归 | ⏸ 未跑：`langchain-openai 0.3.7` 与 deepagents 的 `langchain-core 1.7.7` 版本冲突，评测脚本待评估降级/分离依赖 | 待补 |

**测试基线**：单测 **159 个全部通过**（含新增 Deep Agents 模型工具调用 8 个 + Supervisor stream 6 个），compileall 通过。

**数据质量修复（本轮随 Supervisor 落地一并完成）**：
- `case_metric_value.occurred_on` 年份回填：52 行（2023→2025），构建器 `case_repository._backfill_year` 兜底 + LLM 提示词注入过程年份；
- `temp_max` 日界统计口径：3 行（29/30/31→28/29/30），LLM 提示词明确"日界统计区间取开始日"。

**运行态**：`POST /api/query` 与 `/api/query/stream` 均已走 Supervisor（`supervisor.answer` / `supervisor.stream_answer`，SSE 事件类型保持 retrieval/delta/done 兼容）。
