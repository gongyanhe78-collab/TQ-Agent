# 开放域多目标联网搜索与 write_todos 规划设计方案

日期：2026-11-16
分支：codex/rebuild
状态：已被《2026-11-16-开放域通用联网搜索与多目标规划重设计方案.md》取代

说明：本方案中的 `weather_lookup` 专用工具属于过度限定的实现，不再作为目标架构。
后续开放域问题统一使用通用 `web_search` 工具。

## 一、当前出现的情况

用户问题「今天南昌天气和重庆相比怎么样」被相关性闸门正确识别为非本地知识库问题，
随后直接进入 `general_chat`：

- `SupervisorAgent._answer_impl()` 在相关性判定后立即返回 `_answer_general()`；
- `_answer_general()` 在 Deep Agent 之外执行，不接收 `on_event/on_delta`；
- 因此不会创建 Deep Agent 图，也不会触发 `write_todos`；
- 当前 `build_runtime_tools()` 只注册 PG、Milvus、对象存储与相似个例工具，
  没有可供主 Agent 调用的联网搜索工具；
- 原实现把两个城市塞进一次 `answer_general()`，没有“南昌查询、重庆查询、比较”
  的可观察计划；
- Langfuse trace `e837b8d1e15e8f054b183bd32215377a` 只有 5 个事件、0 个工具，
  约 4.49 秒，确认没有执行多目标检索；
- 当前 DashScope 兼容端点响应未返回 `search_info`/引用元数据，无法证明模型答案
  来自真实联网结果。

## 二、设计目标

1. 开放域多目标比较问题必须进入可规划、可观察的执行图。
2. 多城市问题必须拆成独立子目标，每个城市单独查询。
3. 天气类问题优先使用结构化天气数据，不依赖不可验证的模型记忆。
4. 非天气开放域问题使用通用 `web_search` 兜底。
5. 规划、工具调用和最终回答均支持现有 SSE 执行流与流式回答。
6. 不改变本地知识库、相似个例与普通问答路径的行为。

## 三、方案选择

### 方案 A：继续单次通用回答

只调整提示词，让模型在一次请求中自行比较两个城市。

缺点：没有真实工具调用，没有可观察计划，搜索失败时仍会生成不可验证内容。

### 方案 B：在 `_answer_general()` 中写死两次搜索

用代码直接拆分城市并调用两次 `answer_general()`。

优点：实现简单。
缺点：只适用于固定问法，无法处理非天气问题、多目标扩展或自然语言比较。

### 方案 C：独立开放域主 Agent（采用）

新增 `general_web_agent`，使用与主 Agent 相同的 `write_todos`、流式中间件、
事件回调和重复调用保护；每座城市通过 `weather_lookup` 独立查询，其他开放域问题
通过 `web_search` 查询，最后合成比较回答。

该方案能同时解决规划、可观察性、工具化和实时天气可靠性问题。

## 四、总体架构

```text
POST /api/query/stream
  └─ SupervisorAgent._answer_impl()
       └─ relevance_gate = unrelated
            └─ _answer_general(question, on_event, on_delta)
                 └─ general_web_agent.invoke()
                      ├─ write_todos：南昌天气 / 重庆天气 / 对比
                      ├─ weather_lookup("南昌", "今天")
                      ├─ weather_lookup("重庆", "今天")
                      └─ 最终比较回答（StreamModelMiddleware 逐块输出）
```

## 五、组件设计

### 5.1 GeneralWebAgent

新增 `backend/app/agents/harness/general_web_agent.py`，通过
`langchain.agents.create_agent` 构建：

- 模型：`DASHScope_SUPERVISOR_MODEL`，默认 `qwen3.8-flash`；
- 工具：`weather_lookup`、`web_search`；
- 中间件：
  - `TodoListMiddleware`：提供 `write_todos`；
  - `RepeatCallGuardMiddleware`：防止同一查询无限重复；
  - `StreamModelMiddleware`：最终回答真流式输出。

系统提示要求：

- 单目标简单问题直接查询；
- 多地点、比较、多跳问题必须先 `write_todos`；
- 每个地点必须单独调用工具，禁止把多个城市合并成一个查询；
- 天气问题优先 `weather_lookup`；
- 非天气开放域问题使用 `web_search`；
- 最终只输出结论与来源，不输出思考过程；
- 任一目标查询失败时必须明确说明缺失信息。

### 5.2 weather_lookup

新增 `backend/app/services/web/weather.py`：

```python
def lookup_weather(location: str, date: str = "today") -> dict:
    """查询指定城市的结构化天气数据。"""
```

数据源使用公开 `wttr.in` JSON 接口，实际验证：

- API 容器可访问；
- 支持中文城市名；
- 返回当前温度、体感温度、湿度、降水、风、天气现象；
- 返回当天最高/最低温度和来源 URL。

工具输出固定字段：

```json
{
  "ok": true,
  "location": "Nanchangfu",
  "query_location": "南昌",
  "date": "2026-11-16",
  "current": {
    "temp_c": 18,
    "feels_like_c": 17,
    "humidity": 81,
    "precip_mm": 0.2,
    "weather": "Light drizzle",
    "wind_kmph": 9,
    "wind_direction": "NE"
  },
  "daily": {
    "max_temp_c": 20,
    "min_temp_c": 14
  },
  "source_url": "https://wttr.in/南昌",
  "observed_at": "13:14"
}
```

失败时返回：

```json
{"ok": false, "error": "weather_lookup_failed:RuntimeError", "sources": []}
```

### 5.3 web_search

通用开放域工具继续复用 `DashScopeChatClient.answer_general()`：

- 调用时启用 `enable_search=True`；
- 强制 `search_options.forced_search=True`；
- 返回 `answer`、`query` 和可用来源元数据；
- 工具结果明确标记 `search_metadata_available`；
- 最终回答不得声称存在未返回的来源。

### 5.4 Supervisor 接入

`SupervisorAgent` 增加可选 `general_agent` 依赖：

- 容器启动时构建一次并复用；
- `_answer_general()` 接收 `on_event/on_delta`；
- 执行图时设置 `stream_emit(on_delta)`；
- 使用 `AgentEventCallbackHandler` 收集 `write_todos`、工具调用事件；
- 从图消息中提取最终回答；
- 失败时回退旧版 `answer_general()`，保证服务不中断。

响应保持兼容：

- `route=general_chat`；
- `web_search=true`；
- `agent_runs` 包含规划与工具调用；
- `warnings` 保留“该问题与本地知识库无关，已启用联网搜索回答。”；
- 最终 answer 写入 `llm_status`、trace 和 SSE。

## 六、数据流与错误处理

1. 相关性闸门判定为 `unrelated`；
2. `_answer_general()` 组装包含当前日期与时区的问题；
3. `general_web_agent` 执行 `write_todos`；
4. 天气比较问题分别调用 `weather_lookup`；
5. 工具返回结构化结果；
6. 主 Agent 基于两份结果比较并流式输出；
7. 任一工具失败时，回答明确标注该目标缺少数据；
8. 图不可用/异常时回退单次 `answer_general()`；
9. 无任何可用结果时返回“无法确认”，不生成虚假数值。

## 七、测试计划

1. `weather_lookup`：
   - 解析真实字段结构；
   - 中文城市名；
   - API 失败返回 `ok=false`；
   - 来源 URL 与观测时间存在。
2. `general_web_agent`：
   - 多城市问题先调用 `write_todos`；
   - 南昌、重庆分别调用 `weather_lookup`；
   - 最终回答包含两个城市；
   - 子 Agent 不继承 KB 工具。
3. `SupervisorAgent._answer_general`：
   - `on_event` 收到规划/工具事件；
   - `on_delta` 收到最终回答增量；
   - `agent_runs`、`web_search`、route 正确；
   - general_agent 异常时回退旧路径。
4. 回归：
   - 本地知识库问题不进入 `general_web_agent`；
   - 相似个例、普通问答、流式事件测试保持通过；
   - 全量后端测试通过。

## 八、验收标准

- 提问「今天南昌天气和重庆相比怎么样」时：
  - 出现 `write_todos` 计划事件；
  - 分别出现南昌与重庆两次 `weather_lookup`；
  - 最终回答包含两城同口径温度/天气/降水比较；
  - “Agent 执行流程”不再是 0；
  - 最终回答为流式输出；
- 单城市天气问题仍可单步完成；
- 本地知识库问题行为不变；
- 全量单元测试通过。
