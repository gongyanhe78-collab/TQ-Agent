# 运行期 Rerank 与 100 题 RAGAS 检索评测

> 分支：`codex/rebuild`
> 评测日期：2026-11-11
> 数据基线：24 个个例、166 个文本块、387 条指标、204 张图件
> 黄金集：`backend/evals/retrieval_golden_100.json`
> 精简报告：`backend/evals/retrieval_evaluation_report.json`
> 配套数据评测：`DEV-DOC/evaluation/01-data-metric-extraction-evaluation.md`

---

## 1. 结论

本轮完成三件事：

1. 在运行期检索中接入 `qwen3-rerank`；
2. 从 PostgreSQL 真实 `text_chunk` 构建 100 条可追溯黄金问题；
3. 对同一批问题执行 RRF baseline、rerank 和 RAGAS 上下文评测。

最终结果：

| 指标 | RRF baseline | Rerank | 变化 |
|---|---:|---:|---:|
| Hit@1 | 74.00% | **86.00%** | +12.00pp |
| Hit@3 | 96.00% | **100.00%** | +4.00pp |
| Hit@5 | 99.00% | **100.00%** | +1.00pp |
| Recall@5 | 99.00% | **100.00%** | +1.00pp |
| MRR@5 | 0.8492 | **0.9300** | +0.0808 |
| RRF 前 30 候选召回率 | **100.00%** | - | - |
| RAGAS context_precision | - | **0.9653** | - |
| RAGAS context_recall | - | **1.0000** | - |

结论：当前检索链路不是“指标很低后救火”，而是已经具备较高召回；rerank 的主要价值是把正确块从第 2/3 位提升到第 1 位。`Hit@1 +12pp` 对问答上下文排序和最终引用质量更有意义。

---

## 2. Rerank 接入

### 2.1 模型与端点

```env
DASHSCOPE_RERANK_MODEL=qwen3-rerank
DASHSCOPE_RERANK_ENDPOINT=https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank
RERANK_ENABLED=true
RERANK_CANDIDATE_TOP_K=30
RERANK_TIMEOUT_SECONDS=60
```

注意：Chat 使用自定义 MaaS Base URL，但 rerank 不能从该 Base URL 拼接，必须使用 DashScope 官方原子端点。当前 `.env` 中端点留空时，`Settings` 会回退到官方默认地址。

### 2.2 运行链路

```text
PG 结构化过滤生成 case_id 白名单
  -> Milvus dense + sparse + RRF 召回 candidate_top_k=30
  -> qwen3-rerank
  -> 截断为请求 top_k
  -> PG 装载个例事实
  -> SeaweedFS 图件预签名
```

发送给 rerank 的文档格式为：

```text
标题：{chunk.title}
内容：{chunk.text}
```

### 2.3 降级策略

| 场景 | 行为 |
|---|---|
| 未配置 Key/模型/端点 | 不调用 rerank，直接使用 RRF |
| rerank 网络异常或响应非法 | 回退 RRF 前 `top_k` |
| rerank 返回空结果 | 回退 RRF 前 `top_k` |
| 降级发生 | `warnings` 写入明确原因，不中断问答 |

单元测试覆盖：候选扩召回、top_k 截断、异常回退和配置映射。

---

## 3. 100 题黄金集构建

### 3.1 数据来源

问题不是凭空编写，而是从 PG 中由 `resource/` 下 7 份 PDF 构建的真实 `text_chunk` 采样：

| 维度 | 覆盖结果 |
|---|---:|
| 问题数 | 100 |
| 不同 chunk | 100 |
| 个例数 | 24 |
| 源 PDF 数 | 7 |
| circulation | 30 |
| weather_facts | 39 |
| forecast | 17 |
| summary | 10 |
| warning | 4 |

### 3.2 生成方法

使用 `qwen3.7-flash` 按真实文本块逐条生成问题，约束如下：

- 只能使用该条原文事实；
- 必须带个例日期或过程名；
- 禁止“本文/该段”等无上下文指代；
- 优先解释型或事实描述型问题；
- 答案从原文摘取可验证短语。

生成脚本：`scripts/build_retrieval_golden.py`。

每条黄金记录保留：

```text
question
source_pdf
case_id / case_code / case_title
chunk_id
expected_chunk_ids
expected_chunk_types
chunk_title / chunk_seq
ground_truth
reference_context
```

### 3.3 校验结果

| 校验项 | 结果 |
|---|---:|
| 问题数量 | 100 |
| 问题唯一数 | 100 |
| 目标 chunk 唯一数 | 100 |
| 答案可在原文直接匹配 | 92 |
| 答案为主题事实短摘要 | 8 |
| 个例覆盖 | 24 |
| PDF 覆盖 | 7 |
| 文本块类型覆盖 | 5 |

8 条非逐字答案为原文事实的压缩表达，人工抽查未发现外部知识或事实反转。

---

## 4. 评测协议

为了聚焦 chunk 检索，两组实验使用完全相同的问题、embedding、Milvus 数据和 `top_k=5`：

| 组别 | 链路 |
|---|---|
| baseline | dense + sparse + RRF 前 5 |
| rerank | dense + sparse + RRF 前 30 -> qwen3-rerank -> 前 5 |

本地严格指标定义：

- `Hit@k`：目标 chunk 是否出现在前 k 个结果；
- `Recall@5`：单目标黄金集上等于 Hit@5；
- `MRR@5`：目标 chunk 首次出现名次倒数的平均值；
- `candidate_recall@30`：目标 chunk 是否进入 RRF 前 30，是 rerank 的性能上限。

RAGAS 指标定义：

- `context_precision`：返回上下文中真正支撑参考答案的比例；
- `context_recall`：参考答案所需信息是否被返回上下文覆盖。

本轮没有用最终答案质量指标替代检索指标。用户关注的“命中 chunk”以 Hit@k、Recall@k 和 MRR 为准，RAGAS 作为语义补充。

---

## 5. 两版结果与问题定位

### 5.1 V1：发现一条歧义问题

V1 结果：

| 指标 | baseline | rerank |
|---|---:|---:|
| Hit@1 | 74.00% | 85.00% |
| Hit@3 | 95.00% | 99.00% |
| Hit@5 | 98.00% | 99.00% |
| MRR@5 | 0.8458 | 0.9200 |
| RAGAS context_precision | - | 0.9551 |
| RAGAS context_recall | - | 0.9900 |

V1 唯一漏项为 `ret-021`：

```text
问题：4月20-21日降水大风天气过程中，山西省全省范围的大风蓝色预警是在什么时间发布的？
目标：4月20日09时03分、预警区域为全省的大风蓝色预警块
```

同一过程存在多条“全省大风蓝色预警”，问题没有保留目标块唯一的 `4月20日09时03分`，RAG 返回了另一条同样含“全省”的预警块。根因是黄金问题歧义，不是向量库漏召回。

处理方法：把问题改为唯一时间锚点，并保留目标 chunk 不变：

```text
在4月20-21日降水大风天气过程中，2025年4月20日09时03分发布、预警区域为全省的大风蓝色预警，对平均风力和阵风作了什么预报？
```

### 5.2 V2：最终结果

| 指标 | baseline | rerank |
|---|---:|---:|
| Hit@1 | 74.00% | **86.00%** |
| Hit@3 | 96.00% | **100.00%** |
| Hit@5 | 99.00% | **100.00%** |
| Recall@5 | 99.00% | **100.00%** |
| MRR@5 | 0.8492 | **0.9300** |
| RAGAS context_precision | - | **0.9653** |
| RAGAS context_recall | - | **1.0000** |

### 5.3 分类结果

| 文本块类型 | 数量 | baseline Hit@5 | rerank Hit@5 | rerank MRR@5 |
|---|---:|---:|---:|---:|
| circulation | 30 | 100.00% | 100.00% | 0.9333 |
| forecast | 17 | 94.12% | 100.00% | 0.9118 |
| summary | 10 | 100.00% | 100.00% | 0.9000 |
| warning | 4 | 100.00% | 100.00% | 0.8750 |
| weather_facts | 39 | 100.00% | 100.00% | 0.9487 |

`forecast` 是 baseline 最弱类型，Hit@5 为 94.12%；rerank 将其提升到 100%。这也符合实际：预报服务章节通常包含多条时间和预警，文本相似度高，RRF 容易把目标块排在后面。

---

## 6. 排序提升与回退分析

V2 中：

- rerank 改善 21 条；
- rerank 回退 6 条；
- 回退全部是 `第 1 位 -> 第 2 位`，没有造成 Hit@5 丢失；
- 改善中包含多条第 2/3 位提升到第 1 位。

6 条回退题目的共同特征：

1. 同一过程、同一 `forecast/summary` 类别存在多个高度相似块；
2. 问题中的事实可由多个相邻块共同支持；
3. rerank 选择了另一条也包含答案语义的上下文，导致严格单目标 rank 从 1 变成 2。

这说明 `Hit@5` 已接近饱和，后续优化重点不再是“是否召回”，而是：

- 提升唯一目标块的第 1 位稳定率；
- 区分同过程、同类型的相邻块；
- 为 chunk 标题补充更细粒度的日期、站点或预警时间。

---

## 7. RAGAS 执行说明

评测依赖：

```text
ragas==0.2.15
langchain-openai==0.3.7
```

裁判模型：

```text
qwen3.7-flash
```

执行配置：

```text
样本数：100
指标：context_precision、context_recall
并发：24
超时：180 秒
重试：3 次
```

最终：

```text
context_precision = 0.9653
context_recall = 1.0000
```

`context_recall=1` 与本地 `Hit@5=100%` 保持一致；`context_precision=0.9653` 表示返回的前 5 个上下文中仍有少量相似块被判定为不直接支撑参考答案，但整体已高于建议门禁。

---

## 8. 系统关键指标与建议门禁

| 指标 | 当前值 | 建议门禁 | 用途 |
|---|---:|---:|---|
| candidate_recall@30 | 100.00% | >=98% | 判断 rerank 是否有足够候选 |
| Hit@3 | 100.00% | >=95% | 控制问答上下文噪声 |
| Hit@5 | 100.00% | >=98% | 保证目标证据可被使用 |
| MRR@5 | 0.9300 | >=0.85 | 衡量正确块排序质量 |
| RAGAS context_precision | 0.9653 | >=0.90 | 控制语义无关上下文 |
| RAGAS context_recall | 1.0000 | >=0.95 | 保证参考答案被覆盖 |
| rerank 降级可用性 | 已覆盖测试 | 100% | 外部模型故障不阻断回答 |

其中 `candidate_recall@30` 应先于 rerank 指标观察。如果候选召回下降，继续调 rerank 没有意义，应优先检查 chunk 切分、dense/sparse 权重、RRF 参数和 PG 白名单。

---

## 9. 复现命令

构建黄金集：

```powershell
$env:PYTHONIOENCODING='utf-8'
python scripts/build_retrieval_golden.py
```

执行 baseline + rerank：

```powershell
python scripts/evaluate_retrieval.py --output .tmp/retrieval-evaluation-v2.json
```

补跑 RAGAS：

```powershell
python -m pip install -r requirements-eval.txt
python scripts/evaluate_retrieval.py --ragas-only --output .tmp/retrieval-evaluation-v2.json
```

运行相关测试：

```powershell
python -m unittest backend.tests.unit.services.model_client.test_rerank backend.tests.unit.storage.test_config backend.tests.unit.services.query.test_retrieval backend.tests.unit.scripts.test_build_retrieval_golden backend.tests.unit.scripts.test_evaluate_retrieval -v
```

---

## 10. 运行期回归

rerank 接入后重新执行 5 题真实模型冒烟：

| 指标 | 结果 |
|---|---:|
| 路由准确率 | 100% |
| 个例命中率 | 100% |
| 文本块类型命中率 | 100% |
| 必需事实覆盖率 | 100% |
| 引用支持率 | 100% |

该回归证明 rerank 没有破坏结构化路由、相似个例检索、PG 证据装载和引用校验。

---

## 11. 已知边界与下一步

1. 黄金问题由真实 chunk 经模型生成，和原文存在一定词汇重叠，指标可能偏乐观；下一版应增加人工改写、同义表达和跨块综合问题。
2. 本轮 RAGAS 只跑 `context_precision/context_recall`，没有把最终回答的 `faithfulness/answer_relevancy` 混入 chunk 命中结论。
3. 当前 `Hit@5=100%` 说明这 100 题已达到召回上限，但样本仍是 24 个个例，不能外推到未来全部文档。
4. 6 条 rank 回退没有影响 Hit@5，但会影响回答上下文顺序；后续可通过 rich title（个例 + 日期 + 站点/预警时间）继续优化。
5. rerank 已具备异常回退，但尚未加入熔断、缓存和真实生产时延分位数监控。

下一轮建议：

1. 增加 50 条人工改写问题，专门验证词汇不重叠时的泛化；
2. 增加 hard negative 集，重点覆盖同过程、同灾种、相邻时间块；
3. 记录 rerank P50/P95 延迟和调用失败率；
4. 在问答端增加最终答案的 faithfulness/answer_relevancy 评测，但不替代本轮 chunk 指标。
