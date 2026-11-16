# 开放域多目标联网搜索与 write_todos 规划实现与验证记录

> 已被《2026-11-16-开放域通用联网搜索与多目标规划实现与验证记录.md》取代。
> 本文中的 weather_lookup 属于过时实现，不再作为目标架构。

日期：2026-11-16
分支：codex/rebuild
依据：《2026-11-16-开放域多目标联网搜索与write_todos规划设计方案.md》

## 一、实施结果

非本地知识库问题不再直接走单次 `answer_general`，而是进入独立的
`general_web_agent`：

- 相关性闸门仍负责判断 `related/unrelated`；
- `unrelated` 问题由开放域 Agent 使用 `write_todos` 规划；
- 多城市天气问题分别调用 `weather_lookup`；
- 非天气开放域问题使用 `web_search`；
- 最终回答继续通过 `StreamModelMiddleware` 逐块输出；
- 规划与工具调用通过现有 `agent_event` 实时展示；
- 开放域图异常时回退旧版单次联网回答。

## 二、主要改动

### 2.1 结构化天气查询

新增 `backend/app/services/web/weather.py`：

- 调用 `wttr.in` JSON 接口；
- 支持中文城市名 URL 编码；
- 返回当前温度、体感温度、湿度、降水、风、能见度、天气现象；
- 返回当天最高/最低温度、观测时间和来源 URL；
- 网络失败返回结构化 `ok=false`，不向主 Agent 抛异常。

### 2.2 开放域主 Agent

新增 `backend/app/agents/harness/general_web_agent.py`：

- 使用 `create_agent` 构建独立的 `general_web_agent`；
- 工具白名单只包含 `weather_lookup`、`web_search`；
- 挂载 `TodoListMiddleware`、`RepeatCallGuardMiddleware`、
  `StreamModelMiddleware`；
- 多目标问题先写计划，每个地点单独查询；
- 天气问题优先使用结构化天气工具；
- 非天气开放域问题使用通用联网搜索。

### 2.3 Supervisor 接入

`SupervisorAgent` 新增可选 `general_agent`：

- `_answer_general()` 接收 `on_event/on_delta`；
- 执行开放域图时设置流式 emit 与 Langfuse callback；
- 收集规划、工具调用和生成事件；
- 从天气工具结果提取来源并写入 `citations`；
- 图异常或空回答时回退旧版 `chat.answer_general()`。

服务容器启动时构建并复用开放域 Agent。

## 三、单元测试

新增：

- `backend/tests/unit/services/web/test_weather_lookup.py`
- `backend/tests/unit/agents/harness/test_general_web_agent.py`
- `backend/tests/unit/agents/supervisor/test_general_chat_flow.py`

相关测试验证：

- 天气 JSON 解析字段与来源；
- 中文城市 URL 编码；
- 网络失败结构化返回；
- 开放域工具边界不包含 PG/Milvus；
- `write_todos → 南昌查询 → 重庆查询 → 更新 todo → 比较回答`；
- Supervisor 实时转发 plan/delta；
- 开放域图失败时回退旧版单次联网回答。

定向测试：

```text
Ran 72 tests in 1.138s
OK
```

后端全量回归：

```text
D:\miniconda3\envs\riskMe\python.exe -m unittest discover -s tests -p "test_*.py"

Ran 482 tests in 5.012s
OK (skipped=3)
```

## 四、真实 SSE 验证

问题：`今天南昌天气和重庆相比怎么样`

结果：

- 0.016 秒收到 `start`；
- 2.27 秒出现 `write_todos` 计划；
- 分别调用南昌、重庆两次 `weather_lookup`；
- 9.99 秒第二次更新 todo，所有步骤标记 completed；
- 11.03 秒开始输出最终回答 delta；
- 16.86 秒完成，共输出 627 字符；
- 输出中无“工具调用已达上限”错误。

最终回答包含：

- 南昌/重庆当前温度；
- 天气现象；
- 最高/最低温度；
- 湿度、降水、风、气压、能见度、观测时间；
- 两城比较结论；
- `wttr.in` 来源链接。

## 五、Langfuse 验证

trace id：`205543dce2d93fbe4d35cbac234b238b`

- 总事件：27
- `write_todos`：2 次（初始计划 + 完成更新）
- `weather_lookup`：2 次（南昌、重庆）
- 带首 token 时间的流式 generation：4
- 工具调用上限错误：0
- 总耗时：约 16.74 秒

## 六、页面验证

使用本机 Chrome + Playwright 验证：

- 首个回答内容约 7.49 秒出现；
- 可见回答更新 20 次；
- 最终回答约 440 字符；
- 同时包含“南昌”“重庆”；
- Agent 执行流程显示 4 条规划/工具记录；
- 页面显示两次 `weather_lookup` 与 todo 完成更新；
- 没有再次出现“Agent 执行流程 0”。

截图：

```text
%TEMP%\general_web_agent_verify.png
```

## 七、已知边界

- `weather_lookup` 使用 `wttr.in` 公共数据源，正式生产可替换为有 SLA 的天气 API；
- 通用 `web_search` 仍依赖当前 DashScope 兼容端点的内置搜索能力，且该端点目前不返回
  `search_info`，因此通用搜索无法像天气工具一样提供结构化来源；
- 天气问题已通过结构化工具解决；其他开放域问题后续可接入独立搜索 API。
