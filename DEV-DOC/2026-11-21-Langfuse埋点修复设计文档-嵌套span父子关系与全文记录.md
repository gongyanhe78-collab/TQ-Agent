# Langfuse 埋点修复设计文档：嵌套 span 父子关系与全文记录

> 日期：2026-11-21
> 范围：后端 Langfuse 可观测性埋点（B 路线手动埋点 + A 路线 LangChain callback）
> 状态：设计稿（待评审后实施）

---

## 1. 背景与目标

用户反馈：在 Langfuse 中查看一条 trace（示例：`aaba939afc91bc6c83547867c0f89f48`）时，
**看不到中间结果**——希望看到：

- 每次模型调用的 **prompt 全文**；
- 模型 **响应全文**（含 tool_calls 与 content）；
- 检索的 **中间结果**（pg_find_cases / milvus_search_chunks / object_get_images 的入参与返回）。

本次目标是：让"中间结果"**可靠地、完整地**出现在 Langfuse 的 span 树里，并且字段有正文（而非只有长度/计数）。

---

## 2. 问题现象（附证据）

### 2.1 目标 trace 只有 6 个粗粒度 span

从 ClickHouse `events_core` 直接导出 trace `aaba939afc91bc6c83547867c0f89f48`，全部事件仅 6 条，
**没有任何 GENERATION（模型调用）和 TOOL（工具调用）span**：

| # | name | type | input（仅摘要） | output（仅摘要） |
|---|------|------|-----------------|------------------|
| 1 | supervisor_query | AGENT | question / filters | termination_reason / budget / slots |
| 2 | relevance_gate | CHAIN | question | verdict / confidence / reason / source |
| 3 | pg_agent.step_1 | AGENT | question / slots | status / cases / reflection |
| 4 | milvus_agent.step_2 | AGENT | question / case_ids | status / chunks / reflection |
| 5 | object_agent.step_3 | AGENT | case_ids | status / images / reflection |
| 6 | synthesize | CHAIN | route | llm_used |

- `budget.model_calls=0, tool_calls=3` + span 名称 `pg_agent.step_1/milvus_agent.step_2/object_agent.step_3`
  说明该请求走的是**确定性 agent_loop**（PG→Milvus→Object→synthesize），主 Agent 没有模型规划。
- 唯一一次模型调用发生在 `synthesize` 内的 `chat.answer`，但其 generation span 未挂进本 trace。

### 2.2 同时间段的"孤立 trace"（关键证据）

对全库统计发现：这些"丢失"的中间结果**其实都被记录过，但全部被导出为 `parent_span_id` 为空的独立 trace**：

| 事件类型 | 全库孤立 trace 数量 |
|----------|---------------------|
| deep_synthesize (CHAIN) | 997 |
| chat.function_call (GENERATION) | 350 |
| smart_case_match.node.normalize_input (SPAN) | 304 |
| smart_case_match.node.extract_case_references (SPAN) | 232 |
| pg_find_cases (TOOL) | 131 |
| chat.answer (GENERATION) | 93 |

即：工具调用、模型调用、合成阶段这些 span **被创建并导出了，但没有挂到 `supervisor_query` 根 trace 下**，
在 UI 上表现为"看不到中间结果"。

### 2.3 同步诊断对照实验

用同一套 `root_trace_scope / child_trace_scope`（langfuse SDK 5.2.0）写同步脚本，四层嵌套
（root→child→tool→generation）**全部正确挂载在同一 trace 下**。结论：B 路线机制本身可用，
问题出在真实运行环境（FastAPI 线程池 / 异步边界）导致 OTel 上下文继承不稳定。

### 2.4 其他现象

- 目标 trace 的 metadata 中 `request_id=''`（为空）——说明请求贯穿 ID 未写入。
- SDK 运行时会打印 `Calling end() on an ended span.`（`_end_safe` 重复 end 导致）。

---

## 3. 根因分析

### 3.1 根因①（核心）：嵌套 span 依赖 OTel 隐式上下文，真实运行时继承不稳定

`backend/app/core/langfuse.py` 的 `root_trace_scope / child_trace_scope` 使用
`client.start_as_current_observation(...)`，在 langfuse SDK 5.2.0（OTel 模式）下，
**父子关系依赖 OTel span 上下文（contextvars）隐式继承**。

真实运行环境的问题：

- 非流式接口 `/api/query` 是**同步 `def answer_query`**（`backend/app/api/routes/query.py`），
  FastAPI 会把它调度到**线程池**执行；
- 线程池新线程拿不到事件循环线程里设置的 ContextVar / OTel 当前 span；
- 于是嵌套 observation 要么被导出成**孤立 trace**（父信息丢失），要么**直接未导出**（如本次目标 trace
  自己的工具调用）；
- 只有与根 span 在同一线程、同步创建的 6 个粗粒度 span 正常挂载。

### 3.2 根因②：记录字段只有摘要，没有正文

即使父子关系正常，现有字段也看不到全文：

| 埋点位置 | input 现状 | output 现状 |
|----------|------------|-------------|
| `chat.answer`（chat.py） | `question` + `context_blocks` 长度 + `system_prompt_length` | `content_length` + `answer` 全文 |
| `chat.function_call`（chat.py） | `messages` 条数 + `tools` 个数 | `content_length` + 工具名列表（无 content 全文） |
| `traced_tool`（langfuse.py） | `_summarize_params`（长列表截成 `list[N]`） | `{"hits": N}`（无 cases/chunks 正文） |
| `supervisor_query` / 各 step | question / slots 摘要 | status / 计数 / reflection |

### 3.3 根因③：request_id 贯穿失效

- middleware（`backend/app/main.py`）在事件循环线程调用 `set_request_id()` 设置 ContextVar；
- 同步 endpoint 在线程池执行，`current_request_id()` 读到空；
- 导致 trace metadata `request_id=''`，**无法用 request_id 反查散落的孤立 span**，
  进一步加剧"找不见中间结果"。

### 3.4 附带问题：`_end_safe` 重复 end

`child_trace_scope` 在 `with` 上下文管理器退出（自动 end）后，`finally` 里又调用 `obs.end()`，
SDK 打印 `Calling end() on an ended span.`。虽不致命（同步诊断中 span 仍导出），但属于噪音，
且可能与部分异步场景下的导出异常叠加。

---

## 4. 修复设计方案

### 4.1 核心方案：显式 `trace_context` 挂载（不再依赖 OTel 隐式上下文）

**思路**：自己维护一个"当前 observation 上下文"ContextVar，保存当前 span 的
`trace_id` 与 `span_id`；每个子 observation 创建时**显式**把父级的
`trace_id + parent_span_id` 通过 SDK 的 `trace_context` 参数传给
`start_as_current_observation`。这样即使线程/异步边界丢失 OTel 隐式上下文，
只要我们的 ContextVar 还在（同线程同步调用链，或经 `asyncio.to_thread` 拷贝），
子 span 就一定能挂到父 trace。

**SDK 支持已验证**（langfuse 5.2.0）：

- `LangfuseObservationWrapper` 有 `self.trace_id` 与 `self.id`（span_id）属性，
  可直接读取父 obs 的 id；
- `start_as_current_observation(trace_context={"trace_id": ..., "parent_span_id": ...})`
  会走 `_create_remote_parent_span` + `_create_span_with_parent_context`，
  显式构造父上下文，是 SDK 官方支持的跨服务挂载方式。

**具体改动（`backend/app/core/langfuse.py`）**：

1. 新增 ContextVar：

   ```python
   # 当前 observation 上下文：{"trace_id": str, "span_id": str}，用于显式挂载子 span。
   _obs_ctx_var: ContextVar[dict[str, str] | None] = ContextVar("langfuse_obs_ctx", default=None)
   ```

2. `root_trace_scope`：创建根 obs 后写入 ContextVar：

   ```python
   with client.start_as_current_observation(name=name, as_type="agent", input=input,
                                             metadata=trace_metadata) as obs:
       _set_obs_ctx(obs)          # 保存 obs.trace_id / obs.id
       try:
           yield obs
       finally:
           _end_safe(obs)
           _reset_obs_ctx()       # 退出时清空
   ```

3. `child_trace_scope`：从 ContextVar 读父信息，显式传 `trace_context`，
   创建后更新 ContextVar 为子 obs，退出时恢复父：

   ```python
   parent = _obs_ctx_var.get()
   kwargs = {}
   if parent and parent.get("trace_id") and parent.get("span_id"):
       kwargs["trace_context"] = {
           "trace_id": parent["trace_id"],
           "parent_span_id": parent["span_id"],
       }
   with client.start_as_current_observation(name=name, as_type=as_type,
                                            input=input, **kwargs) as obs:
       prev = _obs_ctx_var.get()
       _set_obs_ctx(obs)
       try:
           yield obs
       finally:
           _end_safe(obs)
           if prev is None:
               _reset_obs_ctx()
           else:
               _obs_ctx_var.set(prev)
   ```

4. 兼容性说明：
   - `a_route_scope` / `a_route_is_active()` 抑制逻辑**保持不变**（Deep 图 A 路线激活期间仍跳过 B 路线）；
   - 根节点仍不传 `trace_context`（避免 SDK 创建 NonRecordingSpan 导致根悬挂，维持现有约定）；
   - 现有调用方（agent.py / qa.py / chat.py / 各 tools）**无需改动**，接口签名不变。

### 4.2 请求上下文跨线程搬运

**推荐方案**：把非流式接口 `/api/query` 的 `def answer_query` 改为
`async def answer_query`，内部用 `asyncio.to_thread(...)` 调用阻塞的
`supervisor.answer(...)`。

理由：

- `asyncio.to_thread` 会把**当前上下文（含 ContextVar）拷贝**到工作线程，
  middleware 设置的 `request_id` 与根 span 的 OTel 上下文都能到达 worker 线程；
- 同时避免同步阻塞事件循环（`answer()` 内部是 requests 阻塞调用）；
- 流式接口 `/api/query/stream` 已是 `async def`，保持现状，但要确认
  `stream_answer()` 内同步执行部分所在线程能拿到 context（如使用
  `asyncio.to_thread` 桥接 SSE 迭代器时同步搬运 request_id——现有
  `_encode_sse_async` 已通过参数传递 request_id，埋点上下文需单独核对）。

**备选方案**（若不想动路由）：在 `answer()` 入口显式
`set_request_id(request_id)`（参数已传入），保证至少 request_id 贯穿；
但 OTel 上下文跨线程仍不可控，故不作为主方案。

### 4.3 B 路线字段补全（全文记录）

统一增加"受控截断"能力，避免全文写入造成 Langfuse 存储膨胀：

```python
# langfuse.py 新增
def _truncate_text(text: str, max_chars: int = 8000) -> str:
    """超长文本截断并追加省略标记；None 原样返回。"""
    if text is None:
        return None
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"…[截断，共{len(text)}字符]"
```

各埋点改动：

1. `chat.answer`（`backend/app/services/model_client/chat.py`）：
   - input 记录完整 `messages`：`{"messages": [system_prompt 全文, question, context_blocks 全文（截断）]}`；
   - 保留 `question`、`context_blocks` 长度、`system_prompt_length` 便于快速过滤；
   - output 保持 `answer` 全文 + `content_length` + usage。

2. `chat.function_call`（`backend/app/services/model_client/chat.py`）：
   - input 记录 `{"messages": 截断后的 messages 全文, "tools": 截断后的工具定义}`；
   - output 增加 `content` 全文（当前只有 content_length + 工具名）。

3. `traced_tool`（`backend/app/core/langfuse.py`）：
   - input 保持参数摘要（参数含敏感/长向量，保留现状）；
   - output 增加检索结果正文：`{"hits": N, "cases": [前5条 case 标题/关键字段], "chunks": [前5条 chunk 文本（截断）]}`；
   - 具体取哪些字段按 `count_key` 对应（cases/chunks/images），统一截断。

4. `supervisor_query` / 各 step（`backend/app/agents/supervisor/agent.py`）：
   - 保持不变（调度层摘要即可），细节由子 span 承载。

### 4.4 A 路线（Deep 图 LangChain callback）核查与兜底

现状：`_invoke_deep_graph` 把 `build_langchain_callback(settings)` 构建的
`CallbackHandler` 传入 `graph.invoke(config={"callbacks": [...]})`，意图由 A 路线记录
图内模型/工具 span；`a_route_scope()` 激活期间 B 路线被抑制。

问题：Deep 图内使用**自定义 dashscope 模型**（`harness/dashscope_chat_model.py`）与
**确定性 @tool 包装工具**（`deep_agents_runtime.build_runtime_tools`），LangSmith 版
`CallbackHandler` 是否能捕获这些调用**未被验证**；历史上出现过图内无 span 的情况。

修复策略（本次一并处理）：

1. **核实 A 路线有效性**：实施后用一条 deep 路径请求验证 CallbackHandler 是否产出
   图内 GENERATION/TOOL span；
2. **兜底开关**：若 A 路线无法覆盖自定义模型/工具，则：
   - 方案 a：关闭 A 路线（`LANGFUSE_A_ROUTE_ENABLED=false`），由 B 路线全量记录
     （4.1 修复后 B 路线挂载可靠）；
   - 方案 b：在 `dashscope_chat_model` 的 `_generate`/`_call` 内部显式创建
     `generation` observation（不依赖 callback），并把 `a_route_scope` 抑制范围
     收窄到"已由 callback 记录的调用"。
   - 推荐先做方案 a（改动最小、最可控），后续如需双记录再做方案 b。

### 4.5 修复 `_end_safe` 重复 end

- `child_trace_scope` / `root_trace_scope` 依赖 context manager 自动 end，
  删除 `finally` 中的显式 `obs.end()`（或改为仅当 context manager
  未自动结束时才 end）；
- 保留 `update_observation` 的异常吞掉逻辑（埋点失败不影响业务）。

### 4.6 其他

- usage 记录：`chat.answer` / `chat.function_call` 已写 `usage_details`，
  `deep_synthesize` / `synthesize` 可选补充 usage 摘要；
- 脱敏：全文记录前对 Authorization / token / key 字段脱敏（复用现有脱敏逻辑）；
- 存储成本：全文记录会增大 ClickHouse 体积，按阈值截断 + 定期清理策略。

---

## 5. 涉及文件清单

| 文件 | 改动 |
|------|------|
| `backend/app/core/langfuse.py` | 显式 trace_context 挂载、obs 上下文 ContextVar、截断工具、traced_tool 输出补正文、_end_safe 修复 |
| `backend/app/api/routes/query.py` | `/api/query` 改 async + `asyncio.to_thread` |
| `backend/app/services/model_client/chat.py` | `chat.answer` / `chat.function_call` input/output 补全文 |
| `backend/app/agents/supervisor/agent.py` | 无（接口不变）；如需 root metadata 补 request_id 则微调 |
| `backend/app/agents/harness/deep_agents_runtime.py` | 视 A 路线核查结果：兜底开关/显式 generation（可选） |
| `backend/.env` | 如需关闭 A 路线：`LANGFUSE_A_ROUTE_ENABLED=false`（可选） |
| `backend/tests/unit/core/test_langfuse_tracing.py` | 新增单元测试 |
| `backend/tests/unit/api/test_query_tracing.py` | 新增路由层埋点测试（可选） |

---

## 6. 验证方案

### 6.1 单元测试（新增）

1. **显式挂载测试**（mock langfuse client）：
   - 根 → 子 → 工具 → generation 四层嵌套，断言每次 `start_as_current_observation`
     收到的 `trace_context` 等于父 obs 的 `trace_id/span_id`；
   - 断言退出后 ContextVar 恢复为父级；
   - 断言无父级时（根）不传 `trace_context`。
2. **截断工具测试**：`_truncate_text` 短文本原样、长文本截断带省略标记、None 兼容。
3. **字段补全测试**：
   - `chat.answer` 的 input 含完整 messages（system_prompt/context_blocks 全文或截断）；
   - `chat.function_call` 的 input 含 messages/tools 全文（截断），output 含 content 全文；
   - `traced_tool` 的 output 含 cases/chunks 正文（截断保护）。
4. **request_id 贯穿测试**：模拟 async endpoint + `asyncio.to_thread`，
   断言 worker 线程内 `current_request_id()` 等于 middleware 设置值。

### 6.2 真实验证（实施后执行）

1. 重新构建/启动后端（Docker 或本地）；
2. 调用一次非流式接口 + 一次流式接口（如"2025年7月28日山西哪个市温度最高"）；
3. 用 ClickHouse 查询该 request_id 对应 trace，确认 span 树：

   ```
   supervisor_query
   ├─ relevance_gate
   ├─ pg_agent.step_1
   │  └─ pg_find_cases (TOOL，input 含参数，output 含 cases 正文)
   ├─ milvus_agent.step_2
   │  └─ milvus_search_chunks (TOOL)
   ├─ object_agent.step_3
   │  └─ object_get_images (TOOL)
   └─ synthesize
      └─ chat.answer (GENERATION，input 含 prompt 全文，output 含 answer 全文)
   ```

   查询命令：

   ```bash
   docker exec risk-master-rebuild-clickhouse-1 clickhouse-client \
     --query "SELECT name, type, parent_span_id, input, output FROM events_core \
              WHERE trace_id='<trace_id>' ORDER BY start_time FORMAT Vertical"
   ```

4. 确认 `request_id` 非空、`parent_span_id` 层级正确、无新增孤立 trace
   （对比实施前后 `parent_span_id=''` 的 `chat.answer/pg_find_cases/chat.function_call` 计数）。

### 6.3 回归

- 后端全量单测：`pytest backend/tests -q`；
- 前端构建（若涉及前端不变则跳过）；
- 重点回归：agent_loop / deep 路径 / 相似个例匹配 / 开放域联网搜索四条链路各打一次，
  确认埋点修复不改变回答内容与路由。

---

## 7. 风险与回退

| 风险 | 说明 | 对策 |
|------|------|------|
| 显式 `trace_context` 在同进程 remote-parent 表现异常 | SDK 5.2.0 官方支持跨服务挂载，但同进程内未充分验证 | 实施后先用 6.2 验证；异常则回退为"根/子同一线程内保持隐式继承 + 仅跨线程处显式挂载" |
| 全文记录增大存储 | messages/检索正文写入 ClickHouse | 截断阈值（8000 字符）+ 定期清理 |
| 同步接口改 async 引入回归 | `asyncio.to_thread` 语义变化 | 单元测试 + 4 条链路回归 |
| A 路线 callback 未覆盖自定义模型 | 图内 span 仍缺失 | 关闭 A 路线（配置开关）由 B 路线全量记录 |

---

## 8. 分阶段实施计划

| 阶段 | 内容 | 验收 |
|------|------|------|
| P0 | 4.1 显式挂载 + 4.5 `_end_safe` 修复 + 对应单元测试 | 单测通过；真实验证 span 树完整挂载 |
| P1 | 4.2 `/api/query` 改 async + `asyncio.to_thread`，request_id 贯穿 | request_id 非空；无新增孤立 trace |
| P2 | 4.3 字段补全（chat.answer / chat.function_call / traced_tool 全文） | 单元测试通过；trace 内可见 prompt/响应/检索正文 |
| P3 | 4.4 A 路线核查与兜底开关 + 6.2 真实验证 + 6.3 回归 | 四条链路 trace 完整、全量单测通过 |


---

## 9. 实施结果与验证记录（2026-11-21）

### 9.1 各阶段落地与测试结果

| 阶段 | 改动文件 | 单元测试 | 结果 |
|------|----------|----------|------|
| P0 | `backend/app/core/langfuse.py`：新增 `_obs_ctx_var` ContextVar + `_set/_reset_obs_ctx`；`child_trace_scope` 显式传 `trace_context`（父 trace_id/span_id）；`root_trace_scope` 退出仅清空上下文；删除 `_end_safe` | `tests/unit/core/test_langfuse.py` 扩展 | **12 passed** |
| P1 | `backend/app/api/routes/query.py`：`answer_query` 改 `async def` + `asyncio.to_thread`（自动拷贝 request_id / OTel 上下文到工作线程） | 新增 `tests/unit/api/test_query_tracing.py`；api 全量 | **2 passed；api 46 passed** |
| P2 | `langfuse.py` 新增 `_truncate_text`/`_summarize_results`，`traced_tool` output 补 cases/chunks 正文；`chat.py` 的 `chat.answer` input 补 `messages` 全文、`chat.function_call` 补 `messages_detail`/`tools_detail`/`content` | core + model_client | **34 passed** |
| P3 | 无代码改动（A 路线开关 `LANGFUSE_A_ROUTE_ENABLED` 已存在） | 全量回归 | **746 passed**（`test_conversation_report.py` 缺 reportlab 为环境缺包，安装后通过） |

### 9.2 真实验证（容器 API 8000，非流式接口）

**快速路径 trace `63d31646e2ba0581672e5891338e2f68`**（5 个 span，请求 2.6s）：

```
supervisor_query (AGENT, 根)
├─ relevance_gate (CHAIN)
├─ deep_prepass.step_1 (AGENT)
│  └─ pg_count_cases (TOOL，挂到子 span)
└─ deep_prepass_synthesize (CHAIN)
```

- metadata `request_id=f350ee2acc3248b697b8c4d19585b6b3`（非空，P1 贯穿生效）。

**深路径 trace `57710fe958a1c32f30ea1b91054df4b2`**（43 个 span，比较类问题 26.1s）：

```
supervisor_query (AGENT, 根)
├─ relevance_gate (CHAIN)
├─ deep_prepass.step_1 (AGENT) └─ pg_find_cases (TOOL)
├─ risk_supervisor_deep_agent (AGENT)          ← A 路线图内
│  ├─ PatchToolCallsMiddleware.before_agent
│  ├─ model (CHAIN) → DashScopeChatModel (GENERATION，prompt 全文)   ×4 次
│  ├─ tools (CHAIN) → write_todos / pg_count_cases / pg_find_cases (TOOL)  全部挂到图内
│  └─ DelegationTailGuard / RepeatCallGuard / TodoList / _ParentNotifier (middleware span)
└─ deep_synthesize (CHAIN)
```

- A 路线图内 span 全部记录（4 次 GENERATION + 多次工具 TOOL），**无新增孤立 trace**（43 个事件同属一个 trace）。

### 9.3 重要新发现：Langfuse 平台侧 200 字符截断（影响"全文可见"目标）

实验：SDK 直发 5000+ 字符 input/output 的 observation，落到 ClickHouse 的结果：

| 表 | input 长度 | output 长度 | 说明 |
|----|-----------|-------------|------|
| `events_full` | 17027 | 5014 | **完整数据**（SDK 侧全文写入成功，P2 生效） |
| `events_core` | 200 | 200 | 物化视图截断 |

根因：langfuse 4.78.0 的 ClickHouse 物化视图 `events_core_mv` 定义中对 input/output/metadata_values 硬编码
`leftUTF8(input, 200)`（见 `0042_add_events_ingestion_attribution_columns.up.sql` 等迁移），
且 **Langfuse UI 查询读的是 `events_core`**（已确认多处 `FROM events_core`），因此 UI 详情页只显示 200 字符。

影响：SDK 侧字段补全（P2）已把完整 prompt/响应/检索正文写入 `events_full`，但 UI 层仍被平台截断，
用户"看到 prompt 全文"的体验目标未完全达成。

后续建议（P4 候选，需确认后再实施）：
1. **平台级修改**：把 `events_core_mv` 的 `leftUTF8(input, 200)` 放大（如 8000），
   需定制 langfuse-web 镜像/entrypoint 固化 SQL，或部署后执行 `ALTER TABLE events_core_mv MODIFY QUERY`；
   注意物化视图只影响新写入，旧数据不回填。
2. **确认 UI 读取路径**：评估 langfuse 是否提供"全量"视图/接口可直接读 `events_full`，避免动平台。
3. 若不宜改平台，可把关键全文放 `metadata`（同样受 200 限制）或接入 Blob 存储集成，代价更高。

