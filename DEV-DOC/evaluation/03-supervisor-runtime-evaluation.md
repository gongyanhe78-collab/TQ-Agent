# 2026-11-11 Supervisor 运行期小步验证记录

> 分支：`codex/rebuild`　参照基准：`codex/evaluation-optimization`（最新版）
> 关联：`DEV-DOC/2026-11-11-Supervisor多智能体架构设计.md`（设计 + 实现状态）
> 目标：验证 Supervisor 主 Agent 真实问答链路，解决"丢字段"与"数据日期错位"两个阻塞问题。

---

## 1. 验证目标与验收问题

**验收问题**：`2025年7月28日山西哪个市温度最高，最高为多少`

**预期答案**：晋中市 介休樊王 46.8℃（对应"7月28日08时-29日08时"日界统计区间）。

---

## 2. 阻塞问题定位（真实复测根因链）

Supervisor 代码落地后真实端到端复测仍拒答，逐层定位到 **3 个根因**：

### 2.1 丢字段：`metric_summary` 压缩时丢弃 location

- 现象：LLM 回答"未明确对应具体城市名称"，但 PG 里 `temp_max.location=介休樊王` 明明存在。
- 根因：`services/query/qa_evidence.py::metric_summary` 压缩指标时只保留 value/unit，丢掉了 `location / occurred_on / stat_count / source_text`。
- 修复：`metric_summary` 保留上述字段（方案 A，直接喂给 LLM）。

### 2.2 指标日期年份错位：occurred_on 全是 2023 年

- 现象：LLM 认为"没有 2025 年数据"而正确拒答。
- 根因：LLM 抽取指标时，原文只有"7月28日"等月日（无年份），模型默认补成了 2023；而个例 `case_record.year=2025`。
- 修复（两层）：
  1. **构建期兜底**：`case_repository.insert_parsed_case` 新增 `_backfill_year()`，写库前把指标日期年份回填为 `case.year`（防未来）；
  2. **LLM 提示词**：`llm_extractor.build_prompt` 注入【过程年份】，并要求无年份日期一律用过程年份。
- 数据迁移：一次性 UPDATE 回填 **52 行**（2023→2025），校验剩余不一致 **0**。

### 2.3 日界统计口径：temp_max 取区间结束日

- 现象：高温个例 `temp_max` 46.8/42.9/42.2 的 `occurred_on=07-29/30/31`，而它们实际属于"7月28日08时-29日08时"等**日界统计区间**（气象上归 7月28日）。
- 根因：LLM 提取时把 `source_text="最高气温介于35-46.8℃之间"` 的指标日期取了区间结束日。
- 修复（两层）：
  1. **数据迁移**：以"source_text 含日界区间 + occurred_on=开始日"的 `temp_ge_35_count` 为锚点，按"最高气温介于 A-B℃"数值精确匹配，把 `temp_max` 回填为锚点开始日（**3 行**：29/30/31→28/29/30）；
  2. **LLM 提示词**：明确"日界统计区间（如 28日08时-29日08时）occurred_on 取区间开始日"。
- 全库扫描：126 条带日期的指标中仅此 3 条口径错误，其余日期与原文一致，未误伤。

---

## 3. 真实复测结果（POST /api/query）

| 阶段 | route | llm_used | answer 摘要 |
|---|---|---|---|
| 修复前（旧进程） | structured_cases | True | 拒答：字段丢失 + 日期错位 |
| 修复后（新进程） | structured_cases | True | **结论：2025年7月28日山西温度最高的地点位于晋中市，最高温度为 46.8℃**（介休樊王，介休市隶属于晋中市），引用 P1（2025-07-06 高温个例） |

**验收通过**：问题"哪个市温度最高"返回了市级结论（晋中）+ 站点（介休樊王）+ 数值（46.8℃）+ 引用。

---

## 4. 验证命令与结果

| 命令 | 结果 |
|---|---|
| `python -m unittest discover -s tests -t .`（backend） | **153 tests OK**（skipped=3 storage integration） |
| `python -m compileall -q backend/app` | 通过 |
| `git diff --check` | 通过（仅 LF/CRLF warning） |
| `docker compose config --quiet` | OK（risk-master-rebuild 5 容器运行） |

---

## 5. 遗留事项

1. **Deep Agents harness 未实际 invoke**：`harness/deep_agents_runtime.py` 已注册工具并成功创建 `CompiledStateGraph`，全链路 invoke 待补（S6）。
2. **`/api/query/stream` 仍走确定性快速路径**（`qa.stream_answer`），未升级 Supervisor；当前非流式接口已切换。
3. **100 题 RAGAS 回归未跑**（S7）：`langchain-openai 0.3.7` 与 deepagents 引入的 `langchain-core 1.7.7` 版本冲突，评测脚本待评估降级或依赖分离。
4. **数据修复仅覆盖已入库数据**：后续重建请直接使用修复后的构建器与提示词（防再错）。

---

## 6. Deep Agents harness 全链路 invoke（S6，2026-11-11）

### 6.1 前置改造
- `DashScopeChatClient.chat()`：新增 OpenAI 兼容 tools / tool_calls 解析（原 `answer` 保持不变）；
- `DashScopeChatModel`：重写为支持 `bind_tools` + tool_calls 的 BaseChatModel（完整消息转换含 ToolMessage）；
- `build_runtime_tools`：三个工具闭包改为**展开参数签名**（langchain @tool 调用方式），内部再组装 Pydantic 契约对象。

### 6.2 真实 invoke 结果（`CompiledStateGraph.invoke`）
问题：`2025年7月28日山西哪个市温度最高，最高为多少`

| 步骤 | 消息 | 说明 |
|---|---|---|
| 1 | HumanMessage | 用户问题 |
| 2 | AIMessage tool_calls | 模型调 `pg_find_cases`，但 `metrics=["max_temperature"]`（**不在契约枚举**） |
| 3 | ToolMessage(error) | 契约校验拒绝，错误回喂模型 |
| 4 | AIMessage tool_calls | 模型**自我修正**改用 `metrics=["temp_max"]` |
| 5 | ToolMessage | 成功返回高温个例（97e348fe，介休樊王 46.8℃） |
| 6 | AIMessage | 最终回答“晋中介休樊王 46.8℃” |

**结论**：bind_tools、契约校验、失败回喂、模型反思重试、工具执行全部生效，Deep Agents 全链路跑通。

## 7. /api/query/stream 升级 Supervisor（2026-11-11）

- `SupervisorAgent.stream_answer()`：调用 `answer()` 后按中文句读切成 SSE 增量；
- 事件序列保持兼容：`retrieval`（证据摘要，不含 answer）→ `delta`（回答增量）→ `done`（完整元数据，不含 answer）；
- 路由 `POST /api/query/stream` 已切换 `container.supervisor.stream_answer`。

### 7.1 真实验证（HTTP SSE）
```
EVENT_TYPES: retrieval, delta, delta, delta, delta, done
DONE route: structured_cases | term: completed | citations: 1
```
回答正确：“结论：2025年7月28日山西温度最高的地区是介休（隶属于晋中市），最高温度为46.8℃。”

## 8. 最终验证汇总（2026-11-11）

| 命令 | 结果 |
|---|---|
| `python -m unittest discover -s tests -t .` | **159 tests OK**（skipped=3 storage integration） |
| `python -m compileall -q backend/app` | 通过 |
| `git diff --check` | 通过（仅 LF/CRLF warning） |
| `POST /api/query` | route=structured_cases，回答“介休市（晋中市）46.8℃” |
| `POST /api/query/stream` | SSE retrieval→delta×4→done，回答完整带引用 |
