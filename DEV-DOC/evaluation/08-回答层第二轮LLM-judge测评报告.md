# 回答层第二轮 LLM-as-judge 测评报告（优化后全量 100 题）

> 日期：2026-11-12
> 分支：`codex/rebuild`
> 脚本：`scripts/evaluate_answer.py` + `scripts/answer_eval/judges.py`（独立于运行期代码，零埋点）
> 数据集：`backend/evals/retrieval_golden_100.json`（100 题，24 个例 / 7 份 PDF）
> judge 模型：`qwen3.7-flash`（temperature=0，DashScope 兼容端点）
> 运行链路：Supervisor 全链路（`container.supervisor.answer`）→ 返回契约 → 自研 claim 级引用判官 + RAGAS faithfulness（0.2.15）
> 数据文件：`DEV-DOC/eval_data/answer-eval-v1-20261112.json`（首轮）、`answer-eval-v2-20261112.json`（本轮，含逐题 answer/claims/evidence/ragas 明细）
> 关联文档：`DEV-DOC/evaluation/06-Agent回答层与引用依据评测设计.md`（设计）、`07-回答层首轮LLM-judge测评结果.md`（首轮）

---

## 1. 一句话结论

按 07 文档优化方向实施后，第二轮全量 100 题结果：**答案正确率 0.94（首轮 0.46）、claim 支撑率 0.8662（0.7821）、引用支撑率 0.9496（0.9157）、引用真实率 1.0（0.9976）、RAGAS faithfulness 0.8411（0.6405）**。

失败题数从 **54 降到 6**，且剩余 6 题**全部是"数据覆盖型拒答"**（预警详情未入库 / 模式检验原文未检索到 / 2024 年数据外延缺失），**没有一题是 judge 误判**。正确率已越过设计门禁（≥0.80），faithfulness 0.8411 距门禁 0.85 仅差 0.009，citation_grounding 已达标（≥0.90）。

---

## 2. 首轮为什么低（根因诊断，已在上一轮记录）

首轮失败 54 题中 **39 题（72%）是拒答**、15 题是内容类错误。经诊断，拒答根因不是"模型不会答"，而是**检索与证据充分性链路**：

| 根因 | 影响 | 说明 |
|---|---|---|
| ① 结构化路由不检索文本块 | 27 题 | `route=structured_cases` 时 `retrieve()` 只查 PG 结构化指标，不检索 Milvus 文本块。模型只拿到 P 引用（指标摘要），拿不到 C 引用（原文细节），`judge_evidence_sufficient` 过早判"证据不足"而拒答 |
| ② 结构化过滤未命中即短路 | 12 题 | 意图解析把 `弱降水` 误展开进 `暴雨` 家族、从 `贝加尔湖西南部` 误提取区域 `西南部`，filters 过严 → PG 查不到 → 直接返回空，不走全库文本检索 |
| ③ judge 判定边界 | 放大/掩盖信号 | 拒答解释段被拆出 10+ 条无引用 claim 稀释 claim_support；`37~40℃` 含 `40℃` 被误判为错；`毫米` vs `mm` 未按单位等价处理 |

内容类 15 题则是**证据字段缺失**（预警期数/冷中心温度未入库、回答与证据冲突），属数据覆盖问题，与检索链路无关。

---

## 3. 本轮做了哪些优化

### 3.1 A 类：运行期检索链路修复（真实提升，直接消灭 33 题拒答）

改动文件：`backend/app/services/query/retrieval.py`

1. **结构化未命中不再短路**：`retrieve()` 中当 `has_structured_filters()` 命中但 PG 查不到个例时，不再直接返回空，而是降级为**全库文本检索**并追加 warning（"结构化条件未命中任何个例，降级为全库文本检索"）。这解决了区域/灾种/日期解析过严导致"明明库里有却查不到"的问题。
2. **结构化路由补充原文文本块**：新增 `_retrieve_structured_with_text()`，`route=structured_cases` 时**个例以 PG 为准、chunks 用 Milvus 混合检索补充**（按 case_id 白名单 + 全库兜底）。理由：PG 指标常缺原文细节（站点名、预警期数、环流成因、模式检验），带回文本块让合成阶段可读原文，模型不再"有指标但没证据"。

验证：39 个旧拒答样本重跑 `retrieve()` → **有文本块 37、有个例 32、全空 0**（修复前 27 / 空 12）。

### 3.2 B 类：judge 判定口径校准（让分数更准，消除系统性偏差）

改动文件：`scripts/answer_eval/judges.py`、`scripts/evaluate_answer.py`（均为评测脚本，不触碰运行期代码）

1. **claim 抽取排除评论句**：`CLAIM_SYSTEM` 明确排除"证据未提供 XX""P1 中只有指标"这类对证据的评论（不是可验证事实），保留结论句——避免拒答解释被拆成一堆无引用 claim 稀释指标。
2. **支撑判定明确单位等价**：`SUPPORT_SYSTEM` 明确 `毫米` ≡ `mm`、`摄氏度` ≡ `℃`。
3. **宽松正确性补两条规则**：数值区间包含判正确（黄金 40℃、回答"37~40℃"应判对）；单位不同但量纲一致判正确。
4. **拒答整段单 claim**：`evaluate_answer.py` 新增 `_is_refused()`，检测到拒答后整段作为 1 条无引用 claim（`refused=true`），不拆解、不跑支撑 judge。

### 3.3 未改动的部分（说明边界）

- Supervisor 多智能体架构、路由划分、`top_k=6`、rerank 策略本轮**均未改动**，聚焦验证"检索证据充分性修复"的效果。
- 本轮只修了检索层 + judge 校准，**未做**：预警详情入库、forecast 文本覆盖增强、2024 年数据构建（见第 6 节后续建议）。

---

## 4. 指标结果：v1 vs v2 对比

### 4.1 总表（100 题全量）

| 指标 | 首轮 v1 | 第二轮 v2 | 变化 | 门禁线 | 达标 |
|---|---:|---:|---:|---:|---:|
| answer_correctness（答案正确率） | 0.4600 | **0.9400** | +0.48 | ≥0.80 | ✅ |
| claim_support_rate（claim 支撑率） | 0.7821 | **0.8662** | +0.0841 | — | — |
| citation_grounding_rate（引用支撑率） | 0.9157 | **0.9496** | +0.0339 | ≥0.90 | ✅ |
| citation_integrity_rate（引用真实率） | 0.9976 | **1.0000** | +0.0024 | — | — |
| RAGAS faithfulness（忠实度） | 0.6405 | **0.8411** | +0.2006 | ≥0.85 | ⚠️ 差 0.009 |

claim 总数：v1 491 条（有引用 415）→ v2 284 条（有引用 258）。减少主要来自"拒答解释不再逐句计分 + 评论句排除"，回答本身更聚焦。

### 4.2 按 question_type 分桶（v1 → v2）

| question_type | n | 正确率 v1→v2 | claim 支撑 v1→v2 | 引用支撑 v1→v2 | v2 faithfulness |
|---|---:|---:|---:|---:|---:|
| circulation | 30 | 0.5333 → **1.0000** | 0.8503 → 0.7917 | 0.9254 → 0.8929 | 0.8369 |
| forecast | 17 | 0.2941 → **0.7647** | 0.5862 → 0.8286 | 0.8205 → 0.9667 | **0.8088（最弱）** |
| summary | 10 | 0.3000 → **0.9000** | 0.6038 → 0.9167 | 0.9697 → 0.9778 | 0.8667 |
| warning | 4 | 0.5000 → **1.0000** | 0.6667 → 0.8182 | 0.8333 → 0.9000 | 0.8113 |
| weather_facts | 39 | 0.5128 → **0.9744** | 0.8394 → 0.9362 | 0.9239 → 0.9888 | 0.8549 |

**说明两点**：
1. `forecast` 仍是系统性弱项（正确率 0.7647、faithfulness 0.8088 最低），与 S7 检索层"forecast cp 最低"一致，属于**原文覆盖与检索**问题而非 judge 问题（见第 6 节）。
2. `circulation` 正确率 1.0 但 claim 支撑率反而从 0.8503 降到 0.7917：因为结构化路由现在带回了原文文本块，回答变得更详细、claim 更多（更细粒度），其中部分 claim 引用的是 P 指标摘要（不含站点级细节），而细节其实在 C 文本块里——这是"claim 引用了 P 但细节在 C"的引用粒度边界，不是答案编造。

### 4.3 失败数变化

| 失败类别 | v1 | v2 |
|---|---:|---:|
| 拒答 | 39 | 6 |
| 内容类错误 | 15 | 0 |
| 合计 | 54 | 6 |

---

## 5. 剩余 6 个失败逐一分析（全部为拒答，且均为数据覆盖型）

| ID | 类型/路由 | 问题 | 黄金答案 | 根因分类 |
|---|---|---|---|---|
| ret-020 | forecast / hybrid | 4月11日11时18分大风黄色预警"预计全省持续受大风影响的时间段" | 4月11日12时-12日20时 | **预警详情原文未切分/检索到**：该时间段写在预警正文，检索到的 C3 只有发布动作，没含"12时-20时"这句 |
| ret-037 | forecast / structured_cases | 5月20日高温橙色预警变更"局部最高气温升至多少度以上" | 40℃以上 | **预警字段缺失**：P1 该个例预警记录为"无"，高温橙色预警内容未入库 |
| ret-088 | forecast / agent_loop | 1月25日10时02分寒潮橙色预警覆盖多少个地市 | 10 个地市列表 | **预警字段缺失**：证据 [P1] 预警记录为"无"，预警覆盖区域未入库 |
| ret-091 | forecast / similar_cases | 2月5~8日寒潮大风，EC 模式 6 日 20 时-7 日 20 时 24h 最低气温预报在哪些区域偏低 | 西部和南部 | **模式检验原文未覆盖**：similar_cases 路由不带文本块，且模式检验/预报偏差段落在检索范围外 |
| ret-029 | weather_facts / agent_loop | 5月21日07时-22日07时 40℃以上县市区个数 | 11 个县（市、区） | **原文细节未检索到**：P3 只有 ≥35℃ 县数（80/97/70 站），40℃ 以上县数细分在原文文本里 |
| ret-096 | summary / similar_cases | 2024年2月山西省气象资料小结优先选用哪两个模式 | CMA_MESO 和 CMA_BJ | **数据外延缺失**：知识库只构建了 2025 年 PDF，2024 年 2 月资料未入库 |

**判断**：这 6 题全部是"证据里确实没有/没检索到"的真实缺失，模型拒答是**正确行为**（符合"不编造"约束），不是 judge 误判，也不是模型能力问题。

---

## 6. 指标计算方式（防止"乱算"质疑）

> 所有判定均由 judge 模型（qwen3.7-flash，temperature=0）对「Supervisor 全链路真实回答 + 本次检索证据」逐条判定，输出严格 JSON 并写入 `answer-eval-v2-20261112.json`（每条 claim 带支撑理由、每题带正确性理由），可逐条人工复核。

1. **answer_correctness** = 正确题数 / 有黄金答案且完成判定的题数（graded=100）。判正确（宽松）：回答含黄金答案的关键数字/地名/结论；数值区间包含判对；量纲一致判对。拒答而黄金存在 → 错。
2. **claim_support_rate** = 被支撑 claim 数 / 全部 claim 数（含无引用 claim；无引用一律视为不被支撑）。分母=284。
3. **citation_grounding_rate** = 有引用且被支撑的 claim 数 / 有引用 claim 数（分母=258）。只衡量"声明了依据的句子"，是防幻觉核心指标。
4. **citation_integrity_rate** = 引用编号全部合法的 claim 数 / 有引用 claim 数（防编造 [C99] 之类）。
5. **RAGAS faithfulness** = RAGAS 0.2.15 内部公式：可被 `retrieved_contexts` 推导的 statements 数 / statements 总数。输入 `user_input=question`、`response=answer`、`retrieved_contexts=证据块全文`。与 citation_grounding 互补：前者上下文整体级，后者 claim 挂钩引用级。

---

## 7. 归因说明（诚实拆分：真实提升 vs 判定口径变化）

为了让结论可信，把本轮指标提升拆成两部分：

- **A 类（检索修复，真实提升，占大头）**：正确率 0.46→0.94、faithfulness 0.6405→0.8411 的提升几乎全部来自"结构化路由补文本块 + 未命中降级全库检索"。证据从"只有指标摘要"变成"原文细节可读"，模型能答、RAGAS 能推导。
- **B 类（judge 校准，消除系统性偏差）**：claim_support（0.7821→0.8662）和 grounding（0.9157→0.9496）的提升包含两部分成分——① 检索修复让证据更充分（真实）；② 拒答整段单 claim、评论句排除、单位/区间等价让判定口径更准（不是放水，而是修正 v1 里"拒答解释拆 10+ 条无引用 claim 稀释指标"和"区间包含误判为错"的偏差）。

如果只想要"纯检索效果"，可对比 4.2 分桶中 forecast/weather_facts 的 grounding 升幅（0.8205→0.9667、0.9239→0.9888）——这两类证据修复效果最明显。

---

## 8. 后续优化建议（按优先级）

1. **预警详情入库（P0，解 ret-020/037/088）**：把每份报告底部预警（发布时间、类型/等级、预计时段、覆盖区域、温度阈值）结构化进 PG `warning` 表 + 原文切分进 Milvus，让"预警类"问题不再依赖运气检索。
2. **forecast 弱项（P0）**：模式检验/预报偏差分析段落单独切分并加入检索范围；评估 `similar_cases` 路由是否也补充文本块（类比 `_retrieve_structured_with_text`），解决 ret-091。
3. **数据外延（P1）**：2024 年 2 月资料 PDF 构建入库，解决 ret-096。
4. **门禁线校准（P1）**：faithfulness 0.8411 距 0.85 差 0.009，可先固化 `--enforce` 门禁脚本，达标后再定最终线；citation_grounding 0.9496 建议保留 ≥0.90。
5. **引用粒度边界（P2）**：circulation 出现"claim 引 P 但细节在 C"，可让合成 prompt 优先把 C 文本块作为站点/预警/环流细节的引用来源，提升 grounding。

---

## 9. 环境与可复现说明

- 评测脚本独立于运行期，**零埋点**：直接调用 `container.supervisor.answer`，只消费返回契约，不修改运行期流程。
- RAGAS faithfulness 采用"临时装 ragas 0.2.15 + langchain-openai 0.3.7（降级 langchain 栈）→ 跑 → 恢复 langchain 1.x（langchain==1.4.10 / langchain-core==1.7.7 / langchain-openai==1.6.2）→ 卸载 langchain-community"流程，已验证 `deepagents`、`SupervisorAgent` 导入正常、后端单测 **228 passed / 3 skipped**。
- 全量逐题明细（answer、claims、verdicts、correctness reason、evidence、ragas per-sample）在 `DEV-DOC/eval_data/answer-eval-v2-20261112.json`；首轮明细在 `answer-eval-v1-20261112.json`，可复跑对比。
- 复跑命令：`python scripts/evaluate_answer.py --output DEV-DOC/eval_data/answer-eval-v2-20261112.json`（全量），`--ragas-only` 复用已有结果只补跑 faithfulness。
