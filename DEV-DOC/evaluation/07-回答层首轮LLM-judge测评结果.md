# 回答层首轮 LLM-as-judge 测评结果（100 题全量）

> 日期：2026-11-12
> 分支：`codex/rebuild`
> 脚本：`scripts/evaluate_answer.py` + `scripts/answer_eval/judges.py`（本轮新增，独立于运行期代码，零埋点）
> 数据集：`backend/evals/retrieval_golden_100.json`（100 题，24 个例 / 7 份 PDF）
> judge 模型：`qwen3.7-flash`（temperature=0，DashScope 兼容端点）
> 运行链路：Supervisor 全链路（`container.supervisor.answer`）→ 返回契约 → 自研 claim 级引用判官 + RAGAS faithfulness
> 关联文档：`DEV-DOC/evaluation/06-Agent回答层与引用依据评测设计.md`（设计方案）

---

## 1. 一句话结论

回答层首轮真实评测结果：**答案正确率 0.46、claim 支撑率 0.7821、引用支撑率 0.9157、引用真实率 0.9976、RAGAS faithfulness 0.6405**，均未达到设计文档的门禁线（正确率 ≥0.80、faithfulness ≥0.85）。

失败 54 题中 **39 题（72%）是"拒答"**（模型称"没有检索到足够证据/无法回答"），属**检索与证据充分性链路问题**，而非 judge 误判；**15 题是内容类错误**（回答与黄金答案冲突或缺失关键值）。本轮按约定**只记录结果、不修改代码**，优化方案留待统一汇总后实施。

---

## 2. 指标计算方式与评判标准

> 说明：所有指标都由 judge 模型（`qwen3.7-flash`，temperature=0）对「Supervisor 全链路真实回答 + 本次检索证据」逐条判定，判定输出严格 JSON 并写入 `.tmp/answer-eval-full.json`（每条 claim 带支撑理由、每题带正确性理由），**可逐条人工复核，不存在"黑盒乱算"**。

### 2.1 各指标定义与公式

**① answer_correctness（答案正确率）**

```text
公式：正确题数 / 有黄金答案且完成判定的题数（graded）
```

- 输入：`question + answer + ground_truth`（黄金短答案）；
- 判「正确」的条件（宽松 rubric）：
  1. 回答包含黄金答案的**关键数字/地名/结论**即算正确；措辞不同、格式不同、补充解释不扣分（如"46.8℃"与"46.8 摄氏度"等价）；
  2. 数值区间包含视为正确（黄金 40℃，回答"37~40℃"应判对）；
- 判「错误」的条件：
  1. **拒答**（"无法回答 / 未提供 / 没有检索到证据"）而黄金答案存在；
  2. 与黄金答案**数值或地点冲突**（如回答 0 期 vs 黄金 38 期）；
- 无黄金答案的题不进分母（单独记录 `correctness_graded`）。

**② claim_support_rate（claim 支撑率）**

```text
公式：被支撑的 claim 数 / 全部 claim 数
```

- **分母 = 全部 claim**（含无引用 claim；无引用 claim 一律视为不被支撑）；
- claim 来源：judge 按语义把回答拆成最小可验证断言，每条标注 `cited_ids`（引用编号，可为空）；
- 支撑判定规则（judge rubric）：
  1. 支撑：证据明确包含该 claim 的事实（数值/地点/结论），允许等价表述；
  2. 数值：完全一致或可由证据推导（区间 35-46.8 含 46.8；"8-10级"推导"9级"）；
  3. 地点：一致或可推导归属（证据"介休樊王"支撑 claim"晋中市"）；
  4. 不支持：证据中无此事实，或与证据冲突（编造数值/地点/结论）；
  5. **无引用证据：一律 false**（reason="无引用证据"）。

**③ citation_grounding_rate（引用支撑率）**

```text
公式：有引用且被支撑的 claim 数 / 有引用的 claim 数
```

- 分母 = `cited_ids` 非空的 claim；分子 = 其中 `supported=true` 的 claim；
- 与 claim_support_rate 的分工：该项只看「声明了依据」的句子，衡量**"引用有但内容是编的"**——是防幻觉的核心指标（RAGAS 上下文级 faithfulness 做不到这个粒度）。

**④ citation_integrity_rate（引用真实率）**

```text
公式：引用编号全部合法的 claim 数 / 有引用的 claim 数
```

- 「合法」= claim 的每个 `cited_ids` 都存在于本次回答的可用引用编号集合（`available_citation_ids`，来自 `response["citations"]`）；
- 防「编造引用编号」（如回答里出现不存在的 `[C99]`）。

**⑤ RAGAS faithfulness（忠实度，RAGAS 0.2.15）**

```text
RAGAS 内部公式：可被 retrieved_contexts 推导的 statements 数 / statements 总数
```

- 流程：RAGAS 先让 LLM 把 `response` 拆成 statements，再逐个判断每个 statement 能否由 `retrieved_contexts` 推导；
- 输入：`user_input=question`、`response=answer`、`retrieved_contexts=证据块全文`；
- 与 citation_grounding 的区别：RAGAS 是**上下文整体级**（不挂钩引用编号），citation_grounding 是**claim 挂钩引用**的细粒度，两者互补。

### 2.2 证据映射规则（judge 拿什么来判）

| 引用类型 | 证据来源（response 返回契约） |
|---|---|
| `[C]` 文本块 | `response["chunks"]` 按 `chunk_id` 取 `title + text` |
| `[P]` 结构化个例 | `response["cases"]` 按 `case_id` 取指标摘要（含 location / occurred_on / stat_count / source_text） |
| `[R]` 参照个例 | `response["reference_cases"]` 同上 |
| `[I]` 图件 | `response["images"]` 按 `image_id` 取图注 caption |
| 找不到映射 | 视为「无证据文本」，支撑判定一律 false |

### 2.3 判定可信度与可复现性

- **全量判定落盘可复核**：`.tmp/answer-eval-full.json` 里每条 claim 带 `supported + reason`，每题带 `correctness + reason`，支持人工抽检，不存在黑盒打分；
- **固定条件可复现**：judge 模型固定（qwen3.7-flash）、`temperature=0`、命令固定，重复运行同一命令结果一致（仅 LLM 概率性存在微小波动）；
- **JSON 解析容错**：judge 输出必须为严格 JSON，解析失败自动重试（≤2 次），重试仍失败则该条按「不支持/不正确」计入明细，不会静默丢弃；
- **已知 judge 边界（已记录，待校准）**：数值区间包含（ret-027）、拒答解释被拆成多条无引用 claim（ret-002）、指标口径等价——这些会造成个别误判，但不影响整体信号（见 §7 优化方向）。

### 2.4 分桶指标口径

`by_question_type` 下的三项（answer_correctness / claim_support_rate / citation_grounding_rate）与总体公式完全一致，只是分子分母按该 `question_type` 过滤后重新计算。

## 3. 测评环境与执行方式

| 项 | 值 |
|---|---|
| 分支 / commit | `codex/rebuild` |
| 执行命令 | `python scripts/evaluate_answer.py --limit 10 --sample by_type`（S1）；`python scripts/evaluate_answer.py`（全量 100）；`python scripts/evaluate_answer.py --ragas-only`（补 faithfulness） |
| 输出 | `.tmp/answer-eval-s1.json`（10 题）、`.tmp/answer-eval-full.json`（100 题，含 ragas_faithfulness） |
| judge 调用数 | 每题约 2~6 次（拆 claim 1 次 + 支撑判断按批 + 正确性 1 次），100 题合计约 500 次左右 |
| RAGAS | `ragas==0.2.15` faithfulness（临时安装/恢复，流程同 S7） |

---

## 4. 总体结果（100 题全量）

| 指标 | 实测 | 目标线（06 文档） | 是否达标 |
|---|---:|---:|:---:|
| answer_correctness（宽松） | **0.46** | ≥ 0.80 | ❌ |
| claim_support_rate | **0.7821** | ≥ 0.90 | ❌ |
| citation_grounding_rate | **0.9157** | ≥ 0.90 | ✅ |
| citation_integrity_rate | **0.9976** | ≥ 0.95 | ✅ |
| RAGAS faithfulness | **0.6405** | ≥ 0.85 | ❌ |

- claim 总数 491，平均每题 4.91 条；有引用 claim 415 条（84.5%），无引用 claim 76 条（15.5%，多为"拒答解释"句）；
- 平均回答长度约 177 字符。

### 3.1 按 question_type 分桶

| question_type | n | 正确率 | claim 支撑率 | 引用支撑率 |
|---|---:|---:|---:|---:|
| circulation | 30 | 0.5333 | 0.8503 | 0.9254 |
| forecast | 17 | **0.2941** | **0.5862** | **0.8205** |
| summary | 10 | 0.3000 | 0.6038 | 0.9697 |
| warning | 4 | 0.5000 | 0.6667 | 0.8333 |
| weather_facts | 39 | 0.5128 | 0.8394 | 0.9239 |

**观察**：`forecast`（模式检验/预警预报类）最弱，与 S7 检索层"forecast RAGAS cp 最低（0.9268）"一致，属于系统性的弱项；`warning` 样本仅 4 题，参考意义有限。

---

## 5. 失败样本分析（54 题）

### 4.1 拒答类：39 题（占失败 72%）

按 question_type：weather_facts 12、forecast 11、circulation 9、summary 6、warning 1。

典型表现：
- "没有检索到足以回答该问题的个例或文本证据。"（如 ret-011/014/016）
- "无法回答。依据：提供的证据 [P1] 仅列出了该个例的灾种、区域、各项气象指标…"（如 ret-009/015/003/004）

**判断（待后续验证）**：大部分拒答是因为**只拿到结构化个例指标（P 引用），文本 chunk（C 引用）没有被检索进来或证据充分性判定过早截断**，导致"指标里有但模型认为证据不足"。这与 S7 检索层 100% 召回（top30）并不矛盾——运行期 Supervisor 的 top_k=6、证据充分性 judge 与检索评测的口径不同。**这是下一轮优化的首要对象。**

### 4.2 内容类：15 题（占失败 28%）

按 question_type：weather_facts 7、circulation 5、forecast 1、summary 1、warning 1。

典型表现：
- ret-070：问发布多少期预警，回答"0 期"，黄金"38 期"（P1 证据预警字段为空 → **预警字段缺失**）；
- ret-090：问冷中心温度，回答 -20.6/-29.9 等，黄金 -48℃（**证据里没有冷中心温度**）；
- ret-032：问国家站/区域站最大降水，回答 100mm，黄金"国家站 59.7mm、区域站 85.2mm"（**回答与证据冲突**）；
- ret-027：回答"37~40℃"区间，黄金"40℃"（**宽松 judge 是否应判定区间包含？待校准**）。

---

## 6. judge 链路质量观察（记录用）

- **claim 拆分**：整体可用；但"拒答+解释"段落被拆出 10+ 条无引用 claim（如 ret-002），拉低 claim_support_rate——后续可把"拒答"整段标记为 `no_answer` 而不是逐句计分；
- **支撑判定**：citation_grounding_rate 0.9157 说明"有引用且被支撑"整体良好；少数 judge 误判（如 ret-003 证据其实含"最低气温 24 小时下降 0.1~8.2℃"却判不支持），属 judge prompt 边界，需小样本校准；
- **引用真实率 0.9976**：模型基本不编造引用编号（仅个别 claim 用了不存在编号），说明 SYSTEM_PROMPT 的引用约束有效。

---

## 7. 优化方向（本轮只记录，后续统一汇总后再改）

按优先级排列，供下一轮统一评估：

1. **检索/证据充分性（影响 39 题拒答，最优先）**
   - 复核 `judge_evidence_sufficient` 的判定阈值与触发条件：是否在"仅 P 引用、无 C 引用"时过早判"证据不足"；
   - 复核 Supervisor 中 Milvus 子 Agent 的 case_id 白名单与 top_k=6 是否足够覆盖目标 chunk（对比 S7 检索层 top30 全召回的口径差）；
   - 计数类/纯文本类问题的路由是否被强制走了结构化路径而没带文本。
2. **证据字段补齐（影响 15 题内容类）**
   - 预警期数（ret-070：P1 预警字段为空）；
   - 冷中心温度等环流数值指标（ret-090）是否缺指标定义或 LLM 抽取漏项；
   - 模式检验类（forecast）指标在 PG 的覆盖。
3. **judge 校准（避免误判掩盖真实信号）**
   - 宽松正确性：数值区间包含（"37~40℃"含"40℃"）应判对；
   - claim 抽取：拒答解释整段归为 `no_answer`；
   - 支撑判定：明确"指标口径不同但数值等价"的边界。
4. **门禁线校准**：首跑后按实测分布调整（如 citation_grounding_rate 0.9157 已达标，可保留 0.90；answer_correctness 0.46 明显偏低，先修检索再定最终线）。

---

## 8. 环境与可复现说明

- 本轮**未修改任何运行期代码**；新增文件：`scripts/evaluate_answer.py`、`scripts/answer_eval/judges.py`、`scripts/answer_eval/__init__.py`；
- RAGAS faithfulness 采用"临时装 ragas（降级 langchain）→ 跑 → 恢复 langchain 1.x"流程，已验证 `deepagents`、`supervisor.agent` 导入正常；
- 全量明细在 `.tmp/answer-eval-full.json`（含逐题 claims/verdicts/correctness/faithfulness），失败样本清单在 `.tmp/answer-eval-failure-summary.json`，可复跑对比；
- 复跑命令与门禁线固化（`--enforce`）留待下一轮与代码修改一起落地。
