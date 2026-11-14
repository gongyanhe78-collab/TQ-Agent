# 2026-11-14 相似个例必达与 deep_synthesize 宽松化设计方案

> 状态：待实施（本次仅设计方案，不改代码）
> 关联分支：codex/rebuild
> 关联 trace：4ef560f99490fbd8f8dc38fdc7295a42（2026-11-14 04:53:57 UTC）

---

## 一、背景与问题（trace 结论回顾）

对"晋南暴雨相似历史过程"类问题，12:54 这条 trace 暴露两个独立问题：

1. **主 Agent 未委派 `smart_case_match_agent`**：Deep 图（`risk_supervisor_deep_agent`）内部只调了 2 次 `milvus_search_chunks`，没有 `task` 工具调用、没有子 Agent span。
2. **Deep 图 final_answer 被 deep_synthesize 丢弃**：`deep_synthesize` 出现两次 `chat.answer`（9.93s + 14.70s = 24.63s），而 `synthesize_with_answer`（采纳 final_answer）不调 chat，说明走了 `qa.synthesize()` 证据约束重写——`final_answer` 因 `verify_answer_against_evidence` 数值断言失败被拒，重写后输出退化成"候选个例摘录"，相似匹配分析丢失。

另有一个**潜伏缺口**（本次虽未触发但必须一并处理）：`_extract_deep_evidence` 目前只识别 `cases/chunks/images/counts/total/groups`，**不识别 `matched_cases/forecast_summary/forecast_tips`**。即使主 Agent 委派了 `smart_case_match_agent`，其返回的 `SmartCaseMatchResponse`（JSON，含 `matched_cases`）也不会被提取进证据与响应——最终输出依然看不到 top3。

## 二、目标

1. 相似个例类问题（`route=similar_cases`）**必达** `smart_case_match_agent`（或等价的结构化匹配结果），不依赖主 Agent 模型自觉；
2. `deep_synthesize` 对相似个例路由**宽松校验**，Deep 图已回复好的内容不再被误杀；
3. 匹配结果（top3 + 预报提示）结构化透传到响应，前端可展示。

## 三、方案 A：保证走相似个例匹配子 Agent（三层保障）

### A-1 提示词强约束（软保障，低成本）

- `_PRODUCTION_SYSTEM_PROMPT` 增加禁止性规则：相似个例类问题（"像历史上哪次/有没有类似过程/相似个例参考/怎么做预报"）**必须委派 smart_case_match_agent**；明确 `milvus_search_chunks` 是原文文本检索，不是相似个例匹配，禁止用其替代。
- `_compose_similar_case_hint` 措辞加强："必须委派 smart_case_match_agent，不要调用 milvus_search_chunks / pg_find_cases 自行罗列"。

> 说明：提示词无法保证模型 100% 服从，仅作第一道防线。

### A-2 代码确定性兜底补调（硬保障，核心）

在 `_run_deep_agent` 中，当 `slots.route == "similar_cases"` 时，Deep 图调用后做一次委派检查与兜底：

```
1) 调用 Deep 图（现状不变）；
2) 从 _extract_deep_evidence 的 delegation_runs / delegation_replies 检查是否委派了 smart_case_match_agent；
3) 若已委派且证据里出现 matched_cases → 跳过兜底（避免重复调用）；
4) 若未委派（或委派了但无 matched_cases）→ 由 Supervisor 确定性补调一次 smart_case_match_search：
   - 构造 SmartCaseMatchRequest：raw_query=用户问题 + 从 slots 提取
     disaster_types / affected_areas / start_date / end_date / date / observation_description；
   - 调用结果（SmartCaseMatchResponse.model_dump()）并入证据集（matched_cases/forecast_summary/forecast_tips）；
   - 追加一条 agent_runs（type=delegate，agent=smart_case_match_agent，来源=supervisor_fallback），
     Langfuse 可见兜底调用。
```

实现位置与依赖：
- 新增私有方法 `_ensure_smart_case_match(state, question)` 到 `SupervisorAgent`；
- 依赖注入：`SupervisorAgent.__init__` 增加可选 `smart_case_match_agent: Any | None = None`（进程级单例 `SmartCaseMatchAgent`，由 `container.py` 构造并传入；与 `router.py` 的懒加载单例同一实例可共用，但需确认复用进程级 retriever/embedding/rerank，避免重复建连）；
- 兜底调用本身要包 try/except：失败只追加 warning，不阻断回答（与 object_agent 的"失败不阻断"策略一致）。

### A-3 委派结果结构化提取（关键，当前缺口）

扩展 `_extract_deep_evidence`：payload 含 `matched_cases / forecast_summary / forecast_tips` 键时并入 `evidence`（当前只处理 cases/chunks/images/counts）。

数据模型扩展：
- `RetrievalResult` 增加字段：`matched_cases: list[dict] = []`、`forecast_summary: dict = {}`、`forecast_tips: list[dict] = []`，并写入 `to_dict()`；
- `AgentState` 增加同名字段（供 `_build_result` 组装）；
- `qa._response` / `_compact_stream_payload` / `_compact_done_payload` 透传这三个字段（前端可展示 top3 + 预报提示）；
- （可选）把 `matched_cases` 的个例转成 `reference_cases`（CaseEvidence），复用既有 citations / 图件装配逻辑。

### A-4 影响面

- `build_production_agent` 的 `main_tools` 仍排除 `smart_case_match_search`（保持"子 Agent 专用"语义），兜底由 Supervisor 层直连 `SmartCaseMatchAgent`，不改变 Deep 图工具面；
- 计数/普通问答路由不受影响（兜底只在 `route=similar_cases` 触发）。

## 四、方案 B：放宽 deep_synthesize

### B-1 similar_cases 路由宽松校验（核心）

在 `_run_deep_agent` 合成前，对 `route == "similar_cases"` 采用宽松校验：

- 给 `verify_answer_against_evidence` 增加参数 `check_numbers: bool = True`；`similar_cases` 路由传 `check_numbers=False`（保留"共 N 次"总量断言，跳过"带单位数值"断言）；
- 理由：相似匹配是**参考分析型**回答（含匹配分数/相似度百分比/主观总结），数值全等校验会误杀——例如"相似度 85%"中的 `85`、匹配分 `0.92` 不在证据数值集里，`_measured_numbers` 会把它当带单位数值校验并判 False；
- 当 `check_numbers=False` 且无总量断言时，`verify` 直接返回 True，`final_answer` 被采纳（走 `synthesize_with_answer`，不调 chat）。

### B-2 校验失败不丢弃 final_answer（兜底，防"回复好了被弄没了"）

即使校验失败（非 similar_cases 或其他原因），不再静默丢弃 Deep 图回答：

- 若 `final_answer` 非空且非回声：**仍采纳** `synthesize_with_answer(final_answer)`，并在 `response.warnings` 追加"Deep Agent 回答未通过证据数值校验，仅供参考"（保留用户满意的内容 + 透明警告）；
- 仅当 `final_answer` 为空或为回声时，才回退 `qa.synthesize(result)`（现状逻辑）。

### B-3 证据侧补强（可选，与 B-1 二选一）

- 把 smart_case_match 返回的 `matched_cases` 数值（retrieval_score / score_breakdown / 相似度百分比）纳入 `_supported_metric_numbers`，减少校验误杀；若已做 B-1，此步可省略。

## 五、数据流总览（similar_cases 正常路径）

```
supervisor_query
└─ _run_deep_agent (route=similar_cases)
   ├─ deep_prepass.step_1 (pg_find_cases)          ← PG 预检（现状）
   ├─ risk_supervisor_deep_agent                   ← Deep 图（可能委派 smart_case_match_agent）
   ├─ [A-2 兜底] smart_case_match_search           ← 未委派时 Supervisor 确定性补调
   ├─ [A-3] _extract_deep_evidence                 ← 扩展识别 matched_cases / forecast_*
   ├─ [B-1/B-2] deep_synthesize                    ← similar_cases 宽松校验，采纳 final_answer
   └─ response                                     ← 含 matched_cases / forecast_summary /
                                                       forecast_tips / delegation_replies
```

## 六、兼容性与风险

- 新增 `RetrievalResult` / `AgentState` 字段均为带默认值的可选字段，不影响既有调用方；
- `verify_answer_against_evidence` 增加 `check_numbers` 参数默认 `True`，非 similar_cases 路径行为不变；
- 兜底补调只在 similar_cases 且未委派时发生，不改变计数/普通问答；
- 风险：兜底补调增加一次 smart_case_match 全管线耗时（8 节点 LLM + PG/Milvus），similar_cases 问题总延迟上升（可接受，用户明确要求必达）；`SmartCaseMatchAgent` 构造需复用进程级客户端避免重复建连。

## 七、测试与验证计划

单元测试（`backend/tests/unit/agents/supervisor/`）：
1. `_extract_deep_evidence`：构造含 `matched_cases/forecast_summary/forecast_tips` 的 ToolMessage，断言被识别；
2. `_run_deep_agent`：similar_cases + Deep 图未委派 → 触发兜底补调（mock smart_case_match_agent），证据含 matched_cases；
3. `_run_deep_agent`：similar_cases + 已委派且有 matched_cases → 不重复补调；
4. verify 宽松校验：similar_cases 路由下含"相似度 85%"的回答通过；普通路由仍严格。

真实调用验证：
1. 复现"晋南暴雨相似历史过程"问题，确认 trace 出现 smart_case_match_agent 委派 span（或 supervisor 兜底 span）；
2. 响应含 `matched_cases`（top3）+ `forecast_summary/forecast_tips`；
3. `answer` 保留 Deep 图 final_answer（deep_synthesize 不再丢弃）；
4. Langfuse trace 验证 matched_cases 相关节点可见。

## 八、分步实施顺序（建议）

1. **A-3 + B-1**（收益最大、改动最小）：扩展证据提取与数据模型 + similar_cases 宽松校验——先让"已委派"的场景结果能透传、已回复内容不被丢；
2. **B-2**：校验失败保留 final_answer + warning；
3. **A-2 + A-1**：确定性兜底补调 + 提示词强约束——保证未委派场景也必达；
4. 真实调用与 Langfuse 验证。


---

## 九、实施与验证记录（A-3 + B-1，已完成）

### 9.1 实际改动

| 文件 | 改动 |
| --- | --- |
| `backend/app/services/query/models.py` | `RetrievalResult` 新增 `matched_cases / forecast_summary / forecast_tips` 字段并写入 `to_dict()` |
| `backend/app/agents/supervisor/state.py` | `AgentState` 新增同名字段并写入 `to_dict()` |
| `backend/app/services/query/qa.py` | `verify_answer_against_evidence` 增加 `check_numbers: bool = True` 参数（相似个例跳过带单位数值断言）；`_response` 透传三个相似匹配字段 |
| `backend/app/agents/supervisor/agent.py` | `_extract_deep_evidence` 识别 `matched_cases / forecast_summary / forecast_tips`；`_run_deep_agent` 写入 state；`_build_result` 组装；`deep_synthesize` 对 `route=similar_cases` 用 `check_numbers=False` 宽松校验；`_compact_stream_payload / _compact_done_payload` 透传 |
| `backend/tests/unit/agents/supervisor/test_deep_path.py` | 新增 4 个用例：`test_extract_deep_evidence_matched_cases`、`test_verify_similar_cases_skips_number_check`、`test_similar_cases_matched_cases_flow_into_response`、`test_similar_cases_deep_answer_with_scores_is_adopted`；`_FakeQa._response` 同步透传 |
| `backend/tests/unit/agents/supervisor/test_supervisor.py` | `_FakeQa` 同步透传三个字段（保持一致） |

### 9.2 单元测试

- supervisor 组：`python -m unittest discover -s tests/unit/agents/supervisor -t . -p "test_*.py"` → **52 个全部通过**（新增 4 个）。
- 后端全量：`python -m unittest discover -s tests/unit -t . -p "test_*.py"` → **309 个全部通过**，无回归。

### 9.3 说明与待验证

- A-2（未委派时 Supervisor 确定性兜底补调）与 A-1（提示词强约束）**未在本轮实施**，仅实施 A-3 + B-1；
- 因此：主 Agent **委派成功**时，matched_cases / forecast_* 会结构化透传到响应（A-3 生效）；主 Agent **仍不委派**时，matched_cases 为空，但 B-1 保证 Deep 图基于 milvus 的回答不再被 deep_synthesize 丢弃（回复不丢）；
- 真实调用验证需**重启后端**（当前 8000 是 PyCharm 启动的旧代码进程），重启后复现"晋南暴雨相似历史过程"：确认 `answer` 保留 Deep 图回答、响应含 `matched_cases`（若委派成功）。
