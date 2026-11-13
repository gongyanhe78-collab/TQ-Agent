# Agent 回答层与引用依据评测设计（LLM-as-judge）

> 日期：2026-11-12
> 分支：`codex/rebuild`
> 关联文档：
> - `DEV-DOC/evaluation/02-runtime-ragas-retrieval-evaluation.md`（检索层历史基线）
> - `DEV-DOC/evaluation/04-100题双层评测方案（检索层与Agent回答层）.md`（双层评测总方案）
> - `DEV-DOC/evaluation/05-S7-100题RAGAS回归测评报告.md`（S7 检索层回归报告）
> - `DEV-DOC/2026-11-11-Supervisor多智能体架构设计.md`（Supervisor 实现）
> 目标：补齐回答层评测——**回答是否有依据（faithfulness）、引用是否真实支撑（citation grounding）、答案对不对（correctness）**，全部采用 LLM-as-judge，judge 模型默认 `qwen3.7-flash`（temperature=0）。

---

## 1. 背景：为什么需要这一层

现有评测（S7）只覆盖检索层（Hit@k / MRR / context_precision / context_recall），而运行期冒烟评测 `scripts/evaluate_runtime.py` 的两个"依据"指标是**规则级**的：

| 现有指标 | 实现 | 缺陷 |
|---|---|---|
| `required_fact_coverage` | `fact in answer`（关键词匹配） | 语义等价（"46.8℃" vs "46.8 摄氏度"）漏判 |
| `citation_supported` | 正则校验"引用编号 ∈ 本次证据编号" | 只验证"编号存在"，**不验证"该引用真的支撑了这句话"** → 引用有但内容是编的照样通过 |

因此需要 LLM-as-judge 回答层评测，补齐三个能力：

1. **answer_correctness（答案对不对）**：宽松 judge 对照黄金答案判断回答是否正确；
2. **faithfulness / answer_relevancy（有依据、不跑题）**：用 RAGAS 0.2.15 现成指标；
3. **citation_grounding（引用是否真实支撑）**：**自研 claim 级引用判官**——把回答拆成可验证断言，逐条验证引用是否支撑，输出"真·引用支撑率"，防幻觉的核心防线。

---

## 2. 评测分层定位

| 层 | 指标 | 测什么 | 触发频率 |
|---|---|---|---|
| 检索层（已有） | Hit@k、MRR、context_precision/recall | 取没取对 chunk | 每次检索链路改动 |
| **回答层（本文新增）** | answer_correctness、faithfulness、answer_relevancy | 最终答案对不对、有没有依据、跑没跑题 | 每次 prompt/证据/编排改动 |
| **引用依据层（本文新增）** | citation_grounding_rate、claim_support_rate、citation_integrity_rate | 每句断言是否真被对应引用支撑（防幻觉） | 与回答层同跑 |
| 行为层（待 S6） | route/tool 准确率、plan 步数 | 工具选没选对、规划对不对 | S6 跑通后 |

定位：检索好是回答好的前提，但回答好还要"合成忠实 + 引用真实 + 答案正确"。回答层与引用依据层共用同一份评测运行（一次跑 Supervisor 全链路，产出 answer + citations + evidence，再喂给 judge）。

---

## 3. 四类指标定义

### 3.1 answer_correctness（宽松 LLM judge）

- 输入：question + answer + ground_truth（黄金短答案，来自 `retrieval_golden_100.json`）。
- 判法：宽松模式——**回答包含黄金答案的关键数字/地名/结论即算对**；措辞不同、补充解释、格式不同不扣分；拒答（"无法回答"）而黄金答案存在 → 错；与黄金答案数值/地点冲突 → 错。
- 聚合：`answer_correctness = 判对题数 / 总题数`。
- 为什么不用 RAGAS 0.2.15：0.2.15 没有 `answer_correctness`（0.3+ 才有），升级会再次触发 `langchain-core` 版本冲突，故自研宽松 judge。

### 3.2 faithfulness / answer_relevancy（RAGAS 0.2.15）

- 输入：`user_input=question`、`response=answer`、`retrieved_contexts=证据块文本`（chunks 的 `title+text` + cases 的指标摘要）。
- 直接用 `ragas.metrics.faithfulness` 与 `answer_relevancy`（0.2.15 已支持），judge 用 `ChatOpenAI(qwen3.7-flash, temperature=0)`。
- 注意：RAGAS 的 faithfulness 是**上下文整体级**（回答句子能否由检索上下文支撑），不挂钩 citation 编号——这正是 3.4 自研判官要补的粒度。

### 3.3 citation_integrity_rate（引用编号真实性）

- 判法：回答中出现的每个引用编号必须存在于本次 `response["citations"]` 的可用编号集合中（等价于现有正则版 `citations_supported`，但按 claim 计数而非整段布尔）。
- 聚合：`citation_integrity_rate = 引用编号合法的 claim 数 / 出现引用的 claim 数`。

### 3.4 citation_grounding_rate / claim_support_rate（自研 claim 级引用判官）★核心

**思想**：回答"有依据"的最细粒度 = 把回答拆成一条条可验证断言（claim），逐条判断"该 claim 引用的证据是否真的支撑它"。

**流程**（每个样本）：

```text
answer
  → ① 拆 claim：judge 拆成最小可验证断言，并标注每个 claim 的引用编号
  → ② 映射证据：cited_ids → 证据全文（C→chunk.text；P→case 指标摘要+source_text；I→图注；R→参照个例）
  → ③ 逐条判断支撑：judge 判断每个 claim 是否被其引用证据支撑（supported / unsupported / no_evidence）
  → ④ 聚合指标 + 输出失败清单
```

**聚合公式**（均按 claim 计数）：

```text
claim_support_rate       = 被支撑的 claim 数 / 全部 claim 数        （无引用声明视为不被支撑）
citation_grounding_rate  = 被支撑的 claim 数 / 有引用的 claim 数     （只看"声明了依据"的句子）
citation_integrity_rate  = 引用编号合法的 claim 数 / 有引用的 claim 数（防编造编号）
unsupported_claims       = [claim_id, text, cited_ids, reason]       （人工抽检用）
```

**三个率的分工**：
- `claim_support_rate`：整体忠实度（含"没给引用就下结论"的句子 → 扣分）；
- `citation_grounding_rate`：**"引用有但内容是编的"的直接防线**——引用编号真实存在，但内容与证据不符时，只有这项能抓住；
- `citation_integrity_rate`：编造引用编号（`[C99]` 不存在）的直接防线。

---

## 4. judge prompt 草案（全部输出严格 JSON）

### 4.1 Claim 抽取 judge

```text
你是气象灾害问答评测助手。任务：把模型回答拆成最小可验证断言（claim），并标注每个 claim 引用的证据编号。

规则：
1. 按语义切分：一个句子可拆成多个独立断言（例："最高气温46.8℃出现在介休樊王"拆成"最高气温为46.8℃"与"出现地点为介休樊王"）。
2. 排除与事实无关的元话（如"根据资料分析""综上所述"），但不排除结论性句子。
3. 每个 claim 必须标注它引用的证据编号（形如 [C1] [P2] [R1] [I3]）；回答里没有引用编号的标注空数组 []。
4. 只输出 JSON，不要输出其他文字：
{"claims":[{"id":1,"text":"最高气温为46.8℃","cited_ids":["C1"]}]}
```

### 4.2 引用支撑 judge（逐条）

```text
你是气象灾害问答评测助手。任务：判断每个 claim 是否被其对应的证据文本支撑。

规则：
1. 支撑：证据文本明确包含该 claim 的事实（数值/地点/结论）。允许等价表述（"46.8℃" vs "46.8摄氏度"）。
2. 数值：必须完全一致，或可由证据推导（区间 35-46.8 包含 46.8 视为支撑；"8-10级"推导"9级"视为支撑）。
3. 地点：必须一致，或可推导归属（证据"介休樊王"支撑 claim"晋中市"）。
4. 不支持：证据中无此事实，或与证据冲突（编造数值/地点/结论）。
5. 证据为空（无引用）：supported 一律 false，reason 写"无引用证据"。
6. 只输出 JSON，不要输出其他文字：
{"verdicts":[{"id":1,"supported":true,"reason":"证据包含最高气温46.8℃"}]}
```

### 4.3 正确性 judge（宽松模式）

```text
你是气象灾害问答评测助手。任务：判断模型回答是否回答了问题且答案正确。

规则（宽松模式）：
1. 回答包含黄金答案的关键数字/地名/结论即算正确；措辞不同、格式不同、补充解释不扣分。
2. 回答拒答（"无法回答/未提供"）而黄金答案存在 → 不正确。
3. 回答与黄金答案数值/地点冲突 → 不正确。
4. 只输出 JSON，不要输出其他文字：
{"correct":true,"reason":"回答包含46.8℃与介休樊王"}

黄金答案：{ground_truth}
```

---

## 5. 评测数据集设计

- **主数据集**：`backend/evals/retrieval_golden_100.json`（100 题）已带 `ground_truth` 与 `reference_context`，可直接作为回答层黄金集；`expected_route` / `expected_case_codes` / `expected_chunk_types` 供行为层复用（`runtime_smoke.json` 已示范该字段）。
- **小步子集**：抽 10 题（5 类 question_type 各 2 题，覆盖 circulation / weather_facts / forecast / summary / warning）先跑通 judge 链路。
- 每个评测样本运行时记录：`question / answer / citations / evidence(chunks+cases+images) / ground_truth / reference_context / route / agent_runs / latency`。

---

## 6. 脚本设计：`scripts/evaluate_answer.py`（独立脚本，零埋点）

### 6.1 脚本与项目的关系（回答"脚本是否独立于项目"）

- **独立**：`scripts/evaluate_answer.py` 与现有 `evaluate_retrieval.py` / `evaluate_runtime.py` 一样，是**独立于 `backend/app` 的评测脚本**，不进运行期代码路径、不参与服务启动；
- 它通过 `build_container(Settings.from_env())` 调用 `container.qa.answer(question, top_k=...)` 触发真实 Supervisor 全链路，然后只消费**返回契约**里的字段。

### 6.2 是否需要给运行期流程埋点（回答）

**不需要**。`answer()` 的返回结构已包含 judge 所需的全部输入：

| judge 需要 | 来源（现有返回字段） |
|---|---|
| 回答 | `response["answer"]` |
| 引用编号与定位 | `response["citations"]`（R/P/C/I + chunk_id/case_id/title） |
| 证据全文 | `response["chunks"]`（含 `text`）、`response["cases"]`（含指标 `source_text`）、`response["images"]`（含 `caption`） |
| 路由/工具轨迹（行为层用） | `response["route"]`、`response["agent_runs"]` |

映射规则：C 引用 → `chunks` 里按 `chunk_id` 取 `text`；P/R 引用 → `cases`/`reference_cases` 里按 `case_id` 取指标摘要与 `source_text`；I 引用 → `images` 里取 `caption`。**judge 调用只存在于评测脚本内，不进入 `qa.answer`**。

**可选埋点（本期不做，仅说明）**：
1. **离线重放 / 历史回归**：若想"不重跑模型、用上次真实回答复测"，需要在 `answer()` 出口把 `question + answer + citations + evidence 快照` 持久化（PG 新表或 JSON 文件）；否则每次评测都要重新跑模型。这是可选增强，不是本期必需。
2. **Langfuse 回放**：`answer()` 已自动记录 trace，但 trace 通常只存 input/output，证据全文是否完整取决于记录内容；如需用它做离线复测，需确认 trace 是否带 `chunks.text`（若不带，则仍走方案 1 的快照埋点）。

### 6.3 命令与输出

```bash
# 小步：10 题
python scripts/evaluate_answer.py --dataset backend/evals/retrieval_golden_100.json --limit 10 --sample by_type
# 全量：100 题
python scripts/evaluate_answer.py --dataset backend/evals/retrieval_golden_100.json
# 只做 judge（复用已有 answer 快照，不重跑模型）
python scripts/evaluate_answer.py --ragas-only  # 或 --judge-only（离线快照模式，待 6.2 可选埋点落地）
```

输出：`.tmp/answer-evaluation.json`（逐题明细 + 指标聚合 + `unsupported_claims` 失败清单）+ 可读报告（Markdown）。

---

## 7. 门禁线（首跑后校准）

| 指标 | 目标线 | 说明 |
|---|---:|---|
| answer_correctness（宽松） | ≥ 0.80 | 沿用 04 文档验收线 |
| faithfulness（RAGAS） | ≥ 0.85 | 幻觉控制 |
| answer_relevancy（RAGAS） | ≥ 0.85 | 答非所问控制 |
| claim_support_rate | ≥ 0.90 | 整体有依据（首跑后校准） |
| citation_grounding_rate | ≥ 0.90 | **真·引用支撑**（首跑后校准） |
| citation_integrity_rate | ≥ 0.95 | 引用编号真实性 |

说明：检索层基线不劣化（Hit@1=0.86、MRR@5=0.93）仍是前提；judge 分数受 judge 模型波动影响（上一轮 context_precision 0.9653→0.9608 已验证），门禁线要留波动区间（如 ±0.02）。

---

## 8. 分阶段实施计划（小步验证，避免一次性烧钱）

| 步骤 | 内容 | 验收 |
|---|---|---|
| S1 | 抽 10 题跑通 judge 链路（拆 claim → 支撑判断 → 正确性） | 脚本跑通；人工核对 claim 拆分质量（拆分过粗/过细样本 ≤2） |
| S2 | 全量 100 题跑回答层 + 引用依据层 | 产出全量报告，按 question_type / source_pdf 分桶 |
| S3 | 失败归因：judge 误判 vs 检索没取到 vs 合成/引用错 | 每类错误至少定位 1 个具体根因 |
| S4 | 修复（judge prompt / 证据格式 / 提示词）后复跑，固化基线 | 分数达门禁线；`--enforce` 接入回归 |

---

## 9. 成本与限制

- **成本**：100 题 ×（1 次拆 claim + 平均 3~6 条 claim × 1 次支撑判断 + 1 次正确性）≈ 500~800 次 LLM 调用（qwen3.7-flash）；RAGAS faithfulness/answer_relevancy 另需 judge 调用。建议先 S1（10 题）验证再全量。
- **依赖**：复用 `ragas==0.2.15`（与 `langchain-core 1.7.7` 冲突已知，跑 RAGAS 时按 S7 报告的"临时安装 + 恢复"流程）；自研 judge 只依赖 `requests` / DashScope，零新增依赖。
- **judge 偏差**：固定 judge 模型 + temperature=0；宽松正确性避免 verbatim 误判；`unsupported_claims` 失败清单供人工抽检，防止 judge 自洽性掩盖真实错误。

---

## 10. 待办清单（进入实现前确认）

1. 从 `retrieval_golden_100.json` 生成回答层子集（含 `expected_route`，复用 `runtime_smoke.json` 字段风格）；
2. 实现 `scripts/evaluate_answer.py`（零埋点，直接消费 `container.qa.answer()` 返回）；
3. 实现 4.1/4.2/4.3 三个 judge prompt（严格 JSON 解析 + 失败重试 1 次）；
4. 实现指标聚合与失败清单输出；
5. S1（10 题）小步验证后固化门禁线。
