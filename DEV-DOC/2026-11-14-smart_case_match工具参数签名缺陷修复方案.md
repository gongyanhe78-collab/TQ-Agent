# 2026-11-14 smart_case_match 工具参数签名缺陷修复方案

> 状态：已实施并验证（2026-11-14 完成签名修复 + 单测 + 真实调用验证）
> 关联分支：codex/rebuild
> 关联 trace：a57829dc9f2a8494690349fc5413b343（2026-11-14 20:18:57，42.29s，35k tokens）

---

## 一、问题现象

用户提交一条晋东南极端暖区暴雨的相似个例匹配问题，Langfuse trace 显示：

- 主 Agent **已委派** `smart_case_match_agent`（有 `task` 工具调用 + 子 Agent span），行为符合预期；
- 但子 Agent 调用 `smart_case_match_search` 工具时**直接崩溃**，报错：
  ```
  build_runtime_tools.<locals>.smart_case_match_search()
  got an unexpected keyword argument 'metric_descriptions'
  ```
- 崩溃沿调用链向上传播，`risk_supervisor_deep_agent / tools / task / smart_case_match_agent / smart_case_match_search` 多层 span 全部 `ERROR`（同一根因的重复标记）；
- 委派失败 → Deep 图整体异常 → `_run_deep_agent` 降级到确定性循环（`_run_agent_loop`）→ 普通检索合成（`synthesize` 两次 `chat.answer` = 首次校验失败重试）→ **最终输出是候选个例摘录，不是相似个例匹配结果**。

## 二、根因分析

### 2.1 工具函数签名与参数 schema 不一致（核心缺陷）

| 位置 | 事实 |
| --- | --- |
| `backend/app/agents/harness/deep_agents_runtime.py:141-156` | `smart_case_match_search()` 函数签名**没有 `metric_descriptions` 参数** |
| `backend/app/agents/smart_case_match/schemas.py:30` | `SmartCaseMatchRequest` **有** `metric_descriptions: dict[str, str]` 字段 |

该工具声明为 `@tool(args_schema=SmartCaseMatchRequest)`，即把完整 schema（含 `metric_descriptions`）暴露给 LLM。`metric_descriptions` 的字段描述是"按灾种识别出的指标及原文描述"——恰好契合用户提交的长实况描述（如"累计降水量普遍…"），因此 LLM 主动填充该参数。deepagents/langchain 执行工具时按**底层函数签名**绑定参数，`metric_descriptions` 不在签名内 → Python 抛 `TypeError: unexpected keyword argument`。

### 2.2 为什么"很多地方 error"却只有一个根因

错误在子 Agent 工具层抛出后逐层冒泡：`smart_case_match_search → smart_case_match_agent → task → risk_supervisor_deep_agent`，每一层都被 Langfuse 标记为 ERROR，视觉上是"很多错误"，实际是同一个异常的传播链。

### 2.3 为什么相似个例匹配没有执行

工具调用在进入 `SmartCaseMatchAgent.run()` **之前**就因参数绑定失败中断（未构造请求、未调用 8 节点管线），所以 `matched_cases` 从未产生；Deep 图异常后降级走普通检索问答，输出自然不是相似匹配结果。

### 2.4 附带事实：`metric_descriptions` 在管线中会被真实消费

- `backend/app/agents/smart_case_match/matching/matching.py:104/135/137`：匹配阶段消费该字段；
- `backend/app/agents/smart_case_match/llm/llm_schemas.py:40`：LLM 任务 schema 消费该字段。

即该字段不是"页面专用死字段"，而是参与匹配与 LLM 近分微调的**有效输入**。因此修复不能简单从 schema 移除（页面/管线都要用），只能让工具函数签名接受并透传。

## 三、详细修改方案

### 3.1 主修：工具函数签名补齐 `metric_descriptions` 并透传（推荐，最小改动）

文件：`backend/app/agents/harness/deep_agents_runtime.py`

```python
def smart_case_match_search(
    process_name: str = "",
    start_date: str = "",
    end_date: str = "",
    date: str = "",
    disaster_types: list[str] | None = None,
    affected_areas: list[str] | None = None,
    observation_description: str = "",
    circulation_description: str = "",
    intensity_description: str = "",
    metric_descriptions: dict | None = None,   # 新增：与 args_schema 保持一致，避免 LLM 传参崩溃
    raw_query: str = "",
    diversity_mode: str = "moderate",
    include_images: bool = True,
    previous_results: dict | None = None,
    follow_up: str = "",
) -> dict[str, Any]:
    """按新灾害过程匹配历史相似个例（固定返回 top3），可携带 previous_results/follow_up 追问。"""
    request = SmartCaseMatchRequest(
        process_name=process_name,
        start_date=start_date,
        end_date=end_date,
        date=date,
        disaster_types=disaster_types or [],
        affected_areas=affected_areas or [],
        observation_description=observation_description,
        circulation_description=circulation_description,
        intensity_description=intensity_description,
        metric_descriptions=metric_descriptions or {},   # 新增透传
        raw_query=raw_query,
        diversity_mode=diversity_mode,
        include_images=include_images,
        previous_results=previous_results,
        follow_up=follow_up,
    )
    ...
```

要点：
- 新增参数为**可选**（默认 None → 透传 `{}`），不传时行为与现状完全一致，不影响现有调用方（页面 `/api/smart-case-match/search`、Supervisor 兜底等）；
- 与 `SmartCaseMatchRequest` schema 字段对齐后，LLM 无论传不传该参数都不会再崩；
- 透传后 LLM 填充的"指标及原文描述"会进入匹配管线（`matching.py` / `llm_schemas.py`），还可能提升匹配质量。

### 3.2 配套 1：单元测试

新增/扩展 `backend/tests/unit/agents/harness/`（或 smart_case_match 测试）用例：

1. `test_smart_case_match_search_accepts_metric_descriptions`：构造工具调用参数含 `metric_descriptions`（mock `SmartCaseMatchAgent` / `PgMilvusDataStore`），断言不再抛 `unexpected keyword argument`，且 `SmartCaseMatchRequest` 收到该字段；
2. 回归：不含 `metric_descriptions` 的调用行为不变（`metric_descriptions={}`）。

### 3.3 配套 2：真实调用验证

复现用户提交的问题（晋东南极端暖区暴雨，长实况描述）：
- 重启后端加载新代码后调用 `POST /api/query`；
- 确认 Langfuse trace 中 `smart_case_match_search` 不再 ERROR，`smart_case_match_agent` 委派 span 正常完成；
- 确认响应含 `matched_cases`（top3）+ `forecast_summary / forecast_tips`（A-3 透传已就绪）；
- 确认 `answer` 保留 Deep 图回答（B-1 宽松校验已就绪）。

### 3.4 建议（二期，非本次必做）

- **A-2 确定性兜底**：在 `_run_deep_agent` 对 `route=similar_cases` 且未委派时由 Supervisor 直接补调 `smart_case_match_search`，保证"必达"不依赖模型自觉；
- **A-1 提示词强约束**：system prompt 增加禁止性规则（本次模型已委派，说明现有提示词基本够用，可作保险）。

## 四、可行性分析

| 维度 | 评估 |
| --- | --- |
| 改动量 | 极小：函数签名 +1 个可选参数、构造处 +1 行透传 |
| 风险 | 低：新增可选参数不破坏现有调用方（默认 None 时行为与现状一致） |
| 兼容性 | 共享 schema `SmartCaseMatchRequest` 不变，页面路由（`router.py`）不受影响 |
| 收益 | 直接消除崩溃根因，使"委派 → 相似匹配 → top3 透传"链路真正跑通；透传的指标描述还能参与匹配（matching.py / llm_schemas.py），可能提升匹配质量 |
| 验证成本 | 低：单测可精确覆盖；真实调用一次即可复现问题问题验证 trace |

结论：**可行**，属于低风险、高收益的最小改动，建议尽快实施。

## 五、验证计划

1. 单元测试：新增工具参数用例 + 后端全量回归（当前 309 个，修复后应全绿）；
2. 真实调用：复现"晋东南极端暖区暴雨"问题，检查 Langfuse trace 与响应字段；
3. 回归：普通检索问答 / 计数类问题各跑一条，确认不受影响。

## 六、实施与验证记录（2026-11-14）

### 6.1 实际改动

文件：`backend/app/agents/harness/deep_agents_runtime.py` 的 `smart_case_match_search()`

1. **新增 `metric_descriptions: dict | None = None`**（方案 3.1，按文档实施）；构造 `SmartCaseMatchRequest` 时透传 `metric_descriptions or {}`。
2. **新增 `progress_id: str = ""`**（实施中发现的新缺口）：`SmartCaseMatchRequest` schema（`schemas.py:32`）含 `progress_id` 字段且带默认值，而函数签名此前也没有该参数。langchain 的 `StructuredTool._parse_input` 会把 schema 中**所有带默认值的字段**补进 kwargs 再绑定到函数，因此即使 LLM 不传 `progress_id`，调用也会抛 `unexpected keyword argument 'progress_id'`。补齐后签名与 schema 全部字段一一对齐。

> 排查结论：`pg_find_cases / pg_count_cases / milvus_search_chunks / object_lookup_images` 四个工具的签名与各自 args_schema 字段完全一致，无同类问题；仅 `smart_case_match_search` 存在两处（`metric_descriptions`、`progress_id`）不一致。

### 6.2 单元测试

新增 `backend/tests/unit/agents/harness/test_smart_case_search_tool.py`（3 个用例）：

- `test_accepts_metric_descriptions_arg`：LLM 按 schema 传入 `metric_descriptions` 不崩溃、字段透传到 `SmartCaseMatchRequest`；
- `test_accepts_progress_id_arg`：不传时 langchain 按默认值补传不崩溃（`progress_id=""`），显式传时透传；
- `test_without_metric_descriptions_defaults_empty`：不传 `metric_descriptions` 时默认 `{}`。

执行结果：`python -m unittest tests.unit.agents.harness.test_smart_case_search_tool` → 3/3 OK；后端全量 `python -m unittest discover -s tests/unit -t . -p "test_*.py"` → 309/309 OK。

### 6.3 真实调用验证

重启后端（`uvicorn app.main:app --port 8000`，需以非沙箱方式启动使进程可访问外网 LLM API）后共做 3 次 `POST /api/query`：

| 次数 | 提问 | 结果 |
| --- | --- | --- |
| 1 | 用户原问题（晋东南极端暖区暴雨，长实况） | 主 Agent 未委派（选择 pg+milvus+object），无工具崩溃，warnings=[] |
| 2 | 用户原问题（重试） | 同上，未委派 |
| 3 | 原问题 + 显式"匹配历史上相似的气象灾害个例/像历史上的哪几次" | **成功委派 smart_case_match_agent**，整条链路跑通 |

第 3 次 Langfuse trace（`1b16301899139e4232edde927a0874ce`，90.84s）：

```
risk_supervisor_deep_agent
├─ write_todos（计划：委派 smart_case_match_agent 做相似个例匹配）
├─ task → smart_case_match_agent（71.89s，无 ERROR）
│  └─ smart_case_match_search（35.39s，无 ERROR，修复前此处崩溃）
│     └─ LangGraph 8 节点全跑通：normalize_input → structured_recall →
│        semantic_supplement → rank_and_select → enrich_cases →
│        extract_case_references → synthesize_forecast_tips → assemble_result
└─ write_todos（完成）+ 最终生成
```

响应确认：

- `delegation_replies[0].reply`：子 Agent 返回完整 Markdown 分析报告（top3 匹配、逐例匹配理由/参考经验/关键差异/历史证据、跨个例综合预报提示）；
- `answer`：主 Agent 基于该报告生成最终回答，**完整包含相似个例匹配结果与预报预警建议**（排名 1：7月2-3日分散性暴雨 0.5764；排名 2：7月7-9日暴雨 0.5690；排名 3：5月21~22日暴雨 0.4415）；
- `warnings`：空（无降级、无校验失败）。

另：直接调用子 Agent 独立入口 `POST /api/smart-case-match/search`（与工具内部同一个 `SmartCaseMatchAgent`）验证管线数据正确性，返回 top3（7月2-3日 0.7726、7月7-9日 0.7185、6月13-14日 0.6144）+ `forecast_summary`（置信度 0.85）+ `forecast_tips`，`warnings=[]`。

### 6.4 遗留问题（不在本次改动范围内）

1. **委派依赖模型自觉（随机性）**：第 1、2 次用用户原问题（"帮我分析一下并作出预警"）时主 Agent 未委派相似匹配，第 3 次显式带"像历史上哪几次"才委派。方案 3.4 的 **A-2 确定性兜底**（`route=similar_cases` 且未委派时 Supervisor 补调 `smart_case_match_search`）仍未实施，若要"必达"需补做。
2. **结构化 `matched_cases / forecast_summary / forecast_tips` 仍为空**：子 Agent 最终输出是 Markdown 文本报告，`_extract_deep_evidence`（`supervisor/agent.py`）只从工具消息的**结构化 JSON payload**里提取这些字段（`payload.get("matched_cases")`），文本回复不会触发，因此 API 响应里这三个结构化字段为空（但 `answer` 与 `delegation_replies[0].reply` 已包含完整内容）。若前端需要结构化 top3 展示，需让子 Agent 以 JSON 形式回传或从 `task` 工具结果中解析。
