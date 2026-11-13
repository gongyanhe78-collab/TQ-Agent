# 2026-11-12 Langfuse 观测改进方案（A 路线 callback / traced_tool 参数摘要 / 补埋点字段）

> 分支：`codex/rebuild`　状态：**已实施（2026-11-12 落地，单元测试 + 端到端冒烟验证通过）**
> 前置文档：《2026-11-12-Langfuse观测数据诊断分析.md》§7 列出了 5 条改进方向，本文把其中前 3 条（也是用户最关心的 3 条）讲清楚：
> 1. 接入 A 路线（LangChain → Langfuse callback，自动展开 Deep Agents 图内部结构）；
> 2. 修 `traced_tool` 工具参数摘要恒为 `{"params": {}}` 的 bug；
> 3. 补埋点字段（modelParameters / prompt / toolCalls / userId / sessionId / statusMessage / tags）。
> 本文所有 SDK 行为均已对照本机安装的 `langfuse==5.2.0`、`deepagents==0.7.35` 源码验证，并标注"预期/需实测"之处。

---

## 0. 结论速览

| # | 改进项 | 一句话结论 |
|---|---|---|
| 1 | A 路线 callback | `create_deep_agent(...)` **没有 callbacks 参数**，必须在 `graph.invoke(..., config={"callbacks": [handler]})` 时传；SDK 5.2.0 的导入路径是 `from langfuse.langchain import CallbackHandler`（不是 `LangfuseCallbackHandler`）；在 `root_trace_scope` 上下文内挂载可自动并入 `supervisor_query` 这条 trace（预期，需实测）。开启后需处理与 B 路线的手动埋点**重复记录**问题。 |
| 2 | 修 `traced_tool` 参数摘要 | bug 根因：装饰器只抓 `kwargs`，而所有调用方都用**位置参数**；修法是在 wrapper 里用 `inspect.signature(fn).bind(*args, **kwargs)` 把位置实参按形参名解析后再摘要，对调用方完全透明，另需处理 pydantic 参数转 dict。 |
| 3 | 补埋点字段 | SDK 5.x 的 `start_observation`/`update` 原生支持 `model_parameters`、`status_message`、`usage_details`、`prompt` 等；`user_id/session_id/tags` 是 trace 级属性，用 `from langfuse import propagate_attributes` 上下文管理器设置，一处设置两条路线都生效。 |

---

## 1. A 路线：接入 LangChain → Langfuse callback

### 1.1 目标与现状

- **现状**：Deep 路径的 trace（如 `35a67ae...`，15 个 observation）里，`chat.function_call`(generation) 与 `milvus_search_chunks`(tool) **全部平铺挂在根 `supervisor_query` 下**，没有 plan（write_todos）、没有主 Agent↔子 Agent 的边界 span。根因：`create_deep_agent(...)` 创建图时未接 Langfuse callback，LangGraph 内部结构没有被展开成 span。
- **目标**：让 Deep Agents 图的内部结构自动渲染成 span 树——计划（write_todos）→ 主 Agent 循环 → 每次 LLM 调用（generation）→ 每次工具调用（tool）→ 子 Agent（agent span）及子 Agent 内部的模型/工具调用。

### 1.2 原理

- LangGraph 执行时，图中的每个 runnable（模型 / 工具 / 链 / 子图）都会通过 LangChain 回调管理器触发 `on_llm_start` / `on_tool_start` / `on_chain_start` / `on_chain_end` 等事件。
- Langfuse 的 langchain 集成把这些事件映射为 observation：LLM → generation、工具 → tool、链 → chain/span、子 Agent → agent。
- 这条路线（A 路线）与现有 B 路线（`child_trace_scope` 手动埋点）互补：A 路线自动、全量、带完整消息内容；B 路线手工、精简、可控。
- **子 Agent 是否继承 callback（已从 deepagents 0.7.35 源码确认）**：`task` 工具内部用
  `subagent.invoke(subagent_state, subagent_config)` 运行子 Agent，源码注释明确“父级 callbacks / tags /
  configurable 会通过 langgraph 的 `ensure_config` 从环境父 config 自动透传到子 Agent”；子 Agent 的输入是
  `{"messages": [HumanMessage(content=委派任务全文)]}`。因此挂给主图的 handler 会覆盖子 Agent 内部的
  模型与工具调用。

### 1.3 SDK 5.2.0 的关键事实（已验证）

1. **导入路径**：`from langfuse.langchain import CallbackHandler`。`langfuse.langchain.__init__` 里 `CallbackHandler = LangchainCallbackHandler`（向后兼容别名），**不存在** `LangfuseCallbackHandler`。该模块要求 `langchain-core>=1`（deepagents 已间接引入，验证可导入）。
2. **`create_deep_agent` 不接受 callbacks**：`inspect.signature` 显示只有 model / tools / system_prompt / middleware / subagents / skills / memory / permissions / backend / interrupt_on / response_format / state_schema / context_schema / checkpointer / store / debug / name / cache。因此 A 路线**不能**在构建图时传 callback，必须在 **invoke 时**通过 LangGraph 的 `config` 传入：
   ```python
   graph_result = self.deep_agent.invoke(
       {"messages": [HumanMessage(content=task_text)]},
       config={"callbacks": [handler]},
   )
   ```
   `CompiledStateGraph.invoke(input, config: RunnableConfig, ...)` 的 config 支持 `callbacks`，；deepagents 0.7.35 源码（`middleware/subagents.py` 注释）已确认父级 callbacks 会自动透传到子 Agent
  （langgraph `ensure_config` 从环境父 config 播种合并），无需为子 Agent 单独挂。最终 span 渲染效果仍需端到端实测。
3. **handler 与现有客户端同源**：`CallbackHandler.__init__` 内部 `self._langfuse_client = get_client(public_key=public_key)`。项目内只初始化一个 Langfuse 实例（`get_langfuse()` 建的 `Langfuse(public_key=..., secret_key=..., host=...)`）时，`CallbackHandler()` 不带参数即取同项目客户端；稳妥写法是显式 `CallbackHandler(public_key=settings.langfuse_public_key)`。
4. **自动并入现有 trace 的机制（已读 SDK 源码）**：
   - `root_trace_scope` / `child_trace_scope` 用 `start_as_current_observation`，把当前 observation 设为 OpenTelemetry 的 current span。
   - `CallbackHandler` 创建根 run 时调用 `_take_root_trace_context()`：若当前 OTel span 有效，**不新建 trace**、也不传 `trace_context`，随后 `start_observation(trace_context=None)` 走 `tracer.start_span(name=...)`，按 OTel 上下文继承当前 span 作为父节点。
   - 结论：在 `_run_deep_agent` 调用 `deep_agent.invoke` 时（正处于 `answer()` 的 `root_trace_scope` 上下文内），把 handler 放进 config，deep 图的 span **预期会自动挂在 `supervisor_query` 根下**（与 `deep_prepass.step_1` 同级）。这是预期行为，**落地时需实测确认**；若不生效，用下面的兜底。
5. **兜底显式关联**：observation 对象暴露 `.trace_id`（trace id）与 `.id`（span id，16 位 hex），可显式关联到现有 span：
   ```python
   handler = CallbackHandler(
       trace_context={"trace_id": root.trace_id, "parent_span_id": root.id},
   )
   ```
   SDK 校验：trace_id 需 32 位小写 hex、span_id 需 16 位小写 hex（`_create_remote_parent_span`）。

### 1.4 具体改法与挂载点建议

- 首选挂载点：`backend/app/agents/supervisor/agent.py` 的 `_run_deep_agent` 中 `self.deep_agent.invoke(...)` 处（约第 376 行），改为：
  ```python
  from app.core.langfuse import build_langchain_callback  # 新增 helper（方案内新增）

  handler = build_langchain_callback()  # 内部：get_langfuse() 为 None 时返回 None
  graph_result = self.deep_agent.invoke(
      {"messages": [HumanMessage(content=task_text)]},
      config={"callbacks": [handler]} if handler else None,
  )
  ```
  helper 建议放在 `backend/app/core/langfuse.py`：
  ```python
  def build_langchain_callback():
      """构建 LangChain → Langfuse 回调处理器；未启用埋点时返回 None。"""
      client = get_langfuse()
      if client is None:
          return None
      from langfuse.langchain import CallbackHandler
      return CallbackHandler(public_key=client.public_key)
  ```
  handler 每次 invoke 新建即可（进程级缓存也可以，但要保证请求结束能 `flush_langfuse()`）。`CallbackHandler` 本身没有 `flush`，flush 走底层客户端（现有 `flush_langfuse()` 已可用）。
- 备选挂载点：在 `backend/app/agents/harness/deep_agents_runtime.py` 里封装 `invoke_deep_agent(graph, task_text)`，统一处理 callback 与 A 路线标记（见 1.5），`_run_deep_agent` 只调用它。

### 1.5 与 B 路线的去重（重要，必须先想清楚）

A 路线开启后，deep 路径里同一件事会被记两次：

| 事件 | B 路线记录 | A 路线记录 |
|---|---|---|
| Deep 图内每次 LLM 调用 | `DashScopeChatClient.chat()` 里的 `child_trace_scope("chat.function_call", generation)` | callback handler 的 `on_llm_end` → generation |
| Deep 图内每次工具调用 | `traced_tool` 的 tool observation（@tool 包装调用 impl 时触发） | langchain `@tool` 的 `on_tool_start/end` → tool span |

建议方案：用 ContextVar 标记 A 路线激活，deep 图 invoke 期间抑制 B 路线的这两处手动埋点：
- 在 `langfuse.py` 增加 `a_route_active: ContextVar[bool]` 与 `set_a_route_active()` / `a_route_active()`；
- `_run_deep_agent` 在 invoke 前后置位（或用 `with` 上下文）；
- `DashScopeChatClient.chat()` 与 `traced_tool` 的 wrapper 检测到标记时跳过 `child_trace_scope`，直接执行业务。
- 这样 A 路线负责 Deep 图内部，B 路线负责确定性路径（fast_path / deep_prepass / qa.synthesize，这些不经 langchain），两段各管一段、不重复。
- 若不处理去重，短期内也可接受（便于对照 A/B 输出），但长期会产生双倍 generation/tool 记录，污染成本与用量统计。

### 1.6 token usage 缺口（A 路线生效后必须补，否则用量/成本仍空）

- 现状：`DashScopeChatModel._generate` 忽略 `run_manager`，返回的 `ChatResult` 不带 `llm_output`；`client.chat()` 也没把 usage 透出。框架层会自动触发 `on_llm_start/on_llm_end`，但 handler 在 `on_llm_end` 拿不到 token usage。
- 补法（与 §3 配套）：让 `chat()` 返回体带上 `usage`，`_generate` 里 `ChatResult(..., llm_output={"token_usage": usage})`，或在 `_generate` 内显式 `run_manager.on_llm_end(result, llm_output=...)`。

### 1.7 验证方法

1. 重启后端，发一条会进入 deep 路径的问题（如包含"实况/详情/对比/原因"等触发词，或结构化证据不足自动升级）。
2. 用下载端点（`/api/traces/{traceId}/download?projectId=risk-master`）核对：
   - `supervisor_query` 根下出现 deep 图子 span（chain/agent/generation/tool），write_todos 计划与 3 个子 Agent 边界可见；
   - 工具 observation 带真实参数（A 路线下 langchain tool span 自带 LLM 传入的关键字参数）；
   - 没有与 B 路线重复的 generation/tool。
3. 对比启用前后的 trace 结构。

---

## 2. 修 `traced_tool` 参数摘要（`{"params": {}}` bug）

### 2.1 bug 复述（真实数据佐证）

- `traced_tool` 的 wrapper：`input={"params": _summarize_params(kwargs)}`，**只收集关键字参数**。
- 而所有调用方都以**位置参数**调用工具实现：
  - `pg_find_cases_impl(settings, params)` / `pg_count_cases_impl(settings, params)`；
  - `milvus_search_impl(settings, params, embedding_client, retriever, reranker)`；
  - `object_lookup_impl(settings, params, ...)`。
- 因此工具 observation 的 input 恒为 `{"params": {}}`（已用真实数据确认：`milvus_search_chunks` input=`{"params": {}}`）。
- **附带问题**：即使将来收到 `params`，`_summarize_params` 的 `isinstance(value, (dict, list, str, int, float, bool))` 对 pydantic 模型不命中，会落到 else 分支只记类型名（`MilvusSearchParams` 等），等于还是看不到参数。需要一并处理。

### 2.2 改法（兼容现有位置参数调用，调用方零改动）

用 `inspect.signature(fn).bind(*args, **kwargs)` 把位置实参按形参名解析成 `param_name → value`，再走摘要：

```python
import inspect
from pydantic import BaseModel

def _summarize_params(params: dict[str, Any]) -> dict[str, Any]:
    """生成工具参数摘要：pydantic 转 dict，长列表/向量只留长度，对象保留类型名。"""
    summary: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, BaseModel):
            value = value.model_dump()          # pydantic v2；v1 用 .dict()
        if isinstance(value, list) and len(value) > 8:
            summary[key] = f"list[{len(value)}]"
        elif key in {"settings", "embedding_client", "retriever", "reranker"}:
            summary[key] = type(value).__name__  # 基础设施参数按类型名缩写
        elif isinstance(value, (dict, list, str, int, float, bool)) or value is None:
            summary[key] = value
        else:
            summary[key] = type(value).__name__
    return summary

def decorator(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            bound = inspect.signature(fn).bind(*args, **kwargs)
            params = dict(bound.arguments)
        except TypeError:
            params = dict(kwargs)
        with child_trace_scope(
            name=name, as_type="tool", input={"params": _summarize_params(params)},
        ) as obs:
            ...  # 原有 try/except/update_observation 逻辑不变
    return wrapper
```

要点：
- `inspect.signature(fn).bind(*args, **kwargs)` 对普通函数完全兼容，**不改任何调用点**（位置参数调用照常解析出形参名）。
- 基础设施参数（settings/embedding_client/retriever/reranker）继续按类型名缩写（保持现状，避免把客户端对象塞进 trace）。
- 核心 `params`（pydantic 模型）转 dict 后，`question/top_k/case_ids` 等真实条件就能进 trace。
- 边界：若未来出现 `functools.partial` / 类方法等包装，用 `inspect.signature(fn, follow_wrapped=True)` 可解包装；当前 4 个工具实现都是普通函数，不受影响。
- 更彻底的替代方案（不推荐优先做）：要求调用方统一改关键字参数。破坏面大（PG/Milvus/Deep 运行时都要改），且对 `@tool` 包装无意义。

### 2.3 验证方法

- 重启后端，发一条 deep 路径问题，下载端点核对 `milvus_search_chunks` / `pg_count_cases` / `object_lookup_images` 的 `input.params` 包含 `question/top_k/case_ids/limit` 等真实摘要（不再是 `{"params": {}}`）。

---

## 3. 补埋点字段

### 3.1 可用的 SDK 字段（已读 langfuse 5.2.0 源码验证）

- `client.start_observation(...)` / `start_as_current_observation(...)` / `obs.update(...)` 原生支持：`name / input / output / metadata / version / level / status_message / completion_start_time / model / model_parameters / usage_details / cost_details / prompt(PromptClient)`。
- trace 级属性（`user_id / session_id / tags / trace_name / environment / version / prompt`）用 `from langfuse import propagate_attributes` 上下文管理器设置，会把属性写进当前 span 并**传播给其后创建的所有子 observation**（OTel 上下文传播）。必须在根 observation 创建后尽早进入。
- observation 对象属性：`.trace_id`、`.id`（span id）。
- 注意：`root_trace_scope` 目前只透传 `name/as_type/input/metadata`（没有 `**kwargs`），要补字段需先给它加 `**kwargs` 透传；`child_trace_scope` 已有 `**kwargs`。

### 3.2 具体清单

| 位置 | 现状 | 补什么 | 怎么补 |
|---|---|---|---|
| `chat.answer` / `chat.function_call`（generation） | 只填了 `model` | `model_parameters={"temperature": ...}` | `child_trace_scope(..., model_parameters={"temperature": 0.1})`；`function_call` 用入参 `temperature` |
| generation prompt | 空 | prompt name/version | 先在 Langfuse 注册 prompt，再 `prompt=client.get_prompt(name, version)` 传入（`start_observation` 的 `prompt` 参数需要 PromptClient）；未注册则跳过，不要硬编 |
| generation toolCalls | 只有数量 `tool_calls: N` | name + args 摘要 | `chat()` 拿到 `tool_calls` 后，`update_observation(gen, output={..., "tool_calls": [{"name": ..., "args": 摘要}]})`；工具定义（tools 列表）可写进 `metadata["tool_definitions"]` |
| agent/tool span | 空 | `status_message` | `child_trace_scope(..., status_message=...)` 或 `update_observation(obs, status_message=...)`；`deep_prepass` 步骤可写 `status="ok"`、终止原因等 |
| trace userId / sessionId | 空 | `user_id` / `session_id` | `answer()` 里 `root_trace_scope` 内尽早进入 `propagate_attributes(user_id=..., session_id=...)`（需在 `langfuse.py` 加 helper 或直接调用） |
| trace tags（route / termination_reason） | 空 | `tags` | 同上 `propagate_attributes(tags=[...])`；或把 route/termination_reason 写进根 metadata |
| 根 output | 有 | 已含 agent_runs/budget/route | 可选优化：把 `agent_runs`（含委派任务全文）拆成独立子 span（如 `delegate.milvus_agent`），而不是只塞进根 output 的 JSON 文本 |
| 评测 scores | 无 | scores | 评测线接入 `client.score(...)` 或 `obs.score_trace(...)`（后续单独做，不在本次范围） |

### 3.3 与 A 路线的配合

- `propagate_attributes` 设置的 trace 级属性（userId/sessionId/tags）对 A 路线自动生成的 span 同样生效（同一套 OTel 上下文传播），所以 userId/sessionId/tags **一处设置、两条路线都受益**，不需要在 A 路线单独补。
- A 路线自动带出 generation 的 input/output 与 model，但仍缺 modelParameters 与 usage（见 1.6）；这两项仍需要按 3.2 在 `chat()` / `_generate` 里补。

---

## 4. 实施顺序、影响面与兼容性

### 4.1 建议实施顺序

1. **先做 §2（traced_tool 参数摘要）**：改动最小、完全独立、零风险，立竿见影看到工具参数。
2. **再做 §3 的低风险项**：`model_parameters` / `status_message` / `userId` / `sessionId` / `tags`，都在现有 scope 上加参数，不动结构。
3. **最后做 §1（A 路线）**：涉及去重、handler 生命周期、usage 透出，改动面最大，建议用配置开关灰度（见 4.2），先验证再全量。

### 4.2 影响面与兼容性

- 涉及文件（均只加不改接口）：
  - `backend/app/core/langfuse.py`：`traced_tool` wrapper 参数解析、`_summarize_params` 支持 pydantic、`root_trace_scope` 加 `**kwargs` 透传、新增 `build_langchain_callback()` 与 A 路线 ContextVar 标记；
  - `backend/app/services/model_client/chat.py`：`chat.answer` / `chat.function_call` 补 `model_parameters`、tool_calls 摘要、usage 透出、A 路线标记下跳过手动埋点；
  - `backend/app/agents/supervisor/agent.py`：`_run_deep_agent` 的 invoke 传 `config={"callbacks": [...]}` 并置 A 路线标记；
  - `backend/app/agents/harness/dashscope_chat_model.py`：`_generate` 返回 `llm_output`（usage）。
- 兼容性：`traced_tool` 与各 scope 保持签名兼容，调用方零改动；未配置 Langfuse 时所有改动静默空操作（沿用现有 `_enabled` 开关模式）。
- 建议新增开关：`langfuse_a_route_enabled`（默认关），deep 图路径按开关决定是否挂 callback，便于回归对比。

### 4.3 验证方法（总体）

1. 重启后端。
2. 发一条**快速路径**问题：确认无回归，且 §3 的字段（modelParameters / tags / userId / sessionId 等）已补齐。
3. 发一条 **deep 路径**问题：确认 A 路线 span 树（plan/子 Agent/LLM/工具）出现、工具参数真实、无重复记录、usage 有值。
4. 全程用下载端点 / IO 懒加载端点核对真实数据，而不是只看列表接口（v4 events_only 列表页 IO 恒为 null，见诊断文档 §6）。

---

## 5. 顺带发现（不阻塞本次，建议一并记录）

- `flush_langfuse()` 已定义但**全仓没有任何调用点**（已搜索 `backend/` 与 `scripts/`）。SDK 有后台批量导出所以数据一般能到，但建议在请求结束 / 进程退出时显式 `flush_langfuse()`，避免极端情况下事件滞留。

---

## 6. 实施记录（2026-11-12，已按 §1~§3 落地）

### 6.1 改动文件

- `backend/app/core/config.py`：新增 `langfuse_a_route_enabled` 字段（环境变量 `LANGFUSE_A_ROUTE_ENABLED`，默认 true；仅在 Langfuse 启用时生效，未配置 key 时无影响）。
- `backend/app/core/langfuse.py`：
  - `traced_tool` 用 `inspect.signature(fn).bind(*args, **kwargs)` 兼容位置参数调用；`_summarize_params` 改为递归摘要（pydantic 模型转 dict、嵌套长列表统一截断为 `list[N]`）；
  - 新增 `a_route_scope()` / `a_route_is_active()`（A 路线去重标记）、`build_langchain_callback()`、`set_trace_tags()`。
- `backend/app/services/model_client/chat.py`：`chat.answer` 补 `model_parameters={"temperature": 0.1}`；`chat()` 在 A 路线激活期间跳过手动埋点、补 `model_parameters`、返回值携带 `usage`、output 记录 tool_calls 名称。
- `backend/app/agents/harness/dashscope_chat_model.py`：`_generate` 把 `chat()` 返回的 usage 放进 `ChatResult.llm_output`，供 A 路线记录用量/成本。
- `backend/app/agents/supervisor/agent.py`：新增 `_invoke_deep_graph()`，A 路线开启时以 `invoke(..., config={"callbacks": [handler]})` 调用并包 `a_route_scope()`；`answer()` 结束时给 trace 打 `route:`/`termination:` tags。
- `backend/tests/unit/core/test_langfuse.py`：新增 6 个用例；顺手补了 `test_dashscope_chat_model.py` 缺失的 `sys.path` 注入（预存在问题，否则全量单测无法收集）。

### 6.2 验证结果

- 单元测试：`backend/tests/unit` 全量 **234 passed**（含新增 langfuse 用例）。
- 端到端冒烟（写入一条 `smoke_a_route` 测试 trace，traceId `88dc52ee62a3aa14272a4e3a9d57466d`）：用 fake 模型 + fake 工具驱动 deep 图，Langfuse 实际生成 span 树：
  - 根 `smoke_a_route`（B 路线）→ `risk_supervisor_deep_agent`（A 路线图根）→ 主 Agent 的 `write_todos` / `task` / `model`（generation）→ `milvus_agent`（agent span，子 Agent 边界）→ 其内部 `model` + `milvus_search_chunks`（tool）→ 主 Agent 汇总；
  - 下载端点核对 IO 内容：`task` 工具 input 含委派全文；`milvus_agent` agent span output 含子 Agent 回复；`milvus_search_chunks` 工具 input 含真实参数（question/case_ids/top_k）；下一条 generation 的 input 含被回喂的工具结果消息。
- 说明：v4 events_only 模式下列表接口 input/output 仍为 null，详情页/下载端点可见（与诊断文档一致）。

### 6.3 已知事项

- `flush_langfuse()` 仍未在请求结束处显式调用（SDK 后台批量导出兜底，数据一般能到；建议后续在请求收尾调用）。
- A 路线开启后，Deep 路径的 LLM / 工具调用由 callback 记录，B 路线（`chat()` / `traced_tool`）在 `a_route_scope()` 期间自动跳过，避免重复；确定性路径（fast_path / prepass / qa.synthesize）仍走 B 路线。
- 关闭 A 路线：`.env` 设置 `LANGFUSE_A_ROUTE_ENABLED=false` 后重启后端。

## 附：已验证事实清单（本次核对依据）

1. SDK 版本：`langfuse==5.2.0`（`D:\miniconda3` 环境），`deepagents==0.7.35`，`langchain_core` 为 deepagents 间接依赖。
2. `from langfuse.langchain import CallbackHandler` 可导入；`LangfuseCallbackHandler` 不存在；`langfuse.langchain.CallbackHandler.py` 中 `CallbackHandler = LangchainCallbackHandler`。
3. `create_deep_agent` 签名无 `callbacks` 参数；`CompiledStateGraph.invoke(input, config=RunnableConfig, ...)` 支持 `config={"callbacks": [...]}`。
4. `CallbackHandler.__init__(*, public_key=None, trace_context=None)`，内部 `get_client(public_key)`；`get_client()` 单项目返回同项目客户端。
5. `CallbackHandler._take_root_trace_context()`：当前 OTel span 有效时不新建 trace、不传 trace_context；`start_observation(trace_context=None)` 用 `tracer.start_span` 继承当前上下文 → 预期自动并入 `supervisor_query`。
6. `_create_remote_parent_span`：trace_id 需 32 位小写 hex，span_id 需 16 位小写 hex；observation 有 `.trace_id` 与 `.id`。
7. `start_observation` / `start_as_current_observation` / `update` 支持的字段清单见 §3.1；trace 级属性用 `propagate_attributes`。
8. `traced_tool` bug 与真实数据：`milvus_search_chunks` input=`{"params": {}}`；调用方全部位置参数。
9. `chat()`（function_call）唯一调用方是 `DashScopeChatModel._generate`（已全仓搜索）；`chat.answer` 由 `QuestionAnswerAgent.synthesize` 调用。
10. deep_agent 构建于 `backend/app/services/container.py`（`build_production_agent`），invoke 发生在 `backend/app/agents/supervisor/agent.py` `_run_deep_agent`（约 376 行），正处于 `root_trace_scope` 上下文内。
11. 真实数据样本：deep trace `35a67ae156f1b74741f154af8193a3e1`；快速路径 trace `dd65186107986bd80c56e3ada5c4fd6f`（见诊断文档）。
12. deepagents 0.7.35 `middleware/subagents.py`：`task` 工具以 `subagent.invoke({"messages": [HumanMessage(description)]}, config)` 运行子 Agent，源码注释确认父级 callbacks 自动透传（langgraph `ensure_config`）。

> 落地实施前，建议先按本文 §1.7 / §4.3 做一次最小验证（只接 callback、不开去重），确认 SDK 5.2.0 + deepagents 0.7.35 的组合行为符合预期，再决定去重与开关的实现细节。
