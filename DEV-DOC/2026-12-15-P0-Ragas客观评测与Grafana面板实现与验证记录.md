# 2026-12-15 P0：Ragas 客观评测接入与 Grafana 面板实现与验证记录

## 一、目标
1. P0-1：完成阶段8 灰度发布的 git 提交收口（代码已实现并同步 Docker）。
2. P0-2：把 Ragas 客观评测接入黄金评测集（faithfulness / answer_relevancy），补齐人工判定之外的客观指标。
3. P0-3：Grafana 看板新增 model_variant 面板，支撑灰度发布的效果对比。

## 二、改动清单（文件级）
| 文件 | 内容 |
|---|---|
| backend/evals/metrics/ragas_metrics.py（新） | Ragas 客观回答指标：样本筛选 + 自定义 DashScopeEmbeddings（openai client 直连）+ faithfulness/answer_relevancy 聚合（NaN 容错） |
| backend/evals/schemas/dataset.py | EvaluationCaseResult 新增 contexts 字段（回答所用检索上下文文本） |
| backend/evals/runners/harness.py | _snapshot_result 快照 chunks 的 title+text 为 contexts |
| backend/evals/cli.py | 真实 runner 快照 contexts；真实模式默认执行 Ragas 指标（--no-ragas 可关） |
| backend/evals/reports.py | Markdown 报告新增「Ragas 客观指标（LLM-as-Judge）」小节 |
| scripts/compare_evaluation_baseline.py | Ragas 指标信息性对比（不进硬门禁，避免 LLM-judge 抖动误报） |
| observability/grafana/dashboards/agent-app.json | 新增面板「模型变体调用分布（灰度对比）」（app_model_variant_calls_total by model） |
| backend/tests/unit/evals/test_metrics.py | 新增 TestRagasMetrics（4 个用例，mock 远端评判） |
| backend/tests/unit/evals/test_harness.py | 新增 contexts 快照用例 |
| backend/tests/unit/evals/test_cli_runner.py | 新增真实 runner contexts 快照用例 |

## 三、实现要点
1. **上下文快照**：真实 runner 与 harness 快照把 Supervisor 返回的 chunks（title+text）写入 EvaluationCaseResult.contexts，供 Ragas 评估。
2. **Ragas 装配**：真实评测完成后默认调用 run_ragas_answer_metrics（--no-ragas 可关闭），结果写入 summary（ragas_ 前缀）。
3. **评判 LLM/Embedding**：复用 DashScope 兼容端点（ChatOpenAI 判分 + 自定义 DashScopeEmbeddings 向量化）；自定义 embeddings 直接用 openai client，绕开 langchain 对空文本回退 input="" 导致的 400 兼容问题。
4. **NaN 容错**：个别样本评判超时返回 NaN，聚合时忽略 NaN，sample_count 统计成功样本数。
5. **门禁策略**：Ragas 指标为信息性指标（不进 GATE_THRESHOLDS 硬门禁），避免 LLM-as-Judge 抖动造成回归误报；基线对比脚本对 ragas_* 指标做展示性对比。
6. **Grafana**：新增面板按 model 聚合 app_model_variant_calls_total 速率，与 Langfuse 的 model_variant 过滤互补。

## 四、单元测试
- 全量单测：849 passed + 1 skipped + 9 subtests passed（基线 843，新增 6 个 Ragas/快照用例）。
- 评测模块：23 passed。

## 五、回归测试（容器真实评测）
- 宿主机 5432 端口被本地 PostgreSQL 占用，评测改在 API 容器内执行（容器网络直连 postgres/milvus/redis）。
- 命令：docker exec -w /app/backend risk-master-rebuild-api-1 python -m evals.cli --gate
- 门禁 6 项全部通过：route_accuracy 0.8167、case_hit_rate 1.0、evidence_id_hit_rate 1.0、required_fact_coverage 0.9355、citation_support_rate 1.0、abstention_accuracy 1.0。
- Ragas 客观指标（宿主机补跑，真实 answer+contexts，38 样本）：
  - ragas_faithfulness = 0.8595
  - ragas_answer_relevancy = 0.7886
  - 成功样本 37（1 个超时被忽略）
- 基线对比（threshold 0.05）：route_accuracy 0.85→0.8167（Δ-0.0333 通过）、required_fact_coverage 0.9032→0.9355（+0.0323 提升）、其余持平，**无回退**。

## 六、Docker / Grafana 同步
- 评测代码 docker cp 到 risk-master-rebuild-api-1（未重建镜像）。
- Grafana dashboard 通过 bind mount 共享宿主机文件，重启 risk-master-rebuild-grafana-1 后 API 验证 9 个面板（含新增「模型变体调用分布」）已加载。

## 七、验收标准对照
| 验收项 | 结果 |
|---|---|
| 阶段8 git 提交 | 通过（a80ea91） |
| Ragas faithfulness/answer_relevancy 接入黄金集 | 通过（0.8595 / 0.7886） |
| 评测报告含客观指标 | 通过（summary + Markdown 小节） |
| Grafana model_variant 面板 | 通过（9 面板，API 验证） |
| 单元测试 / 回归测试 | 849 全绿；真实评测门禁全绿；基线对比无回退 |

## 八、遗留与建议
1. Ragas 每次真实评测会额外消耗 LLM/embedding 调用（约 5-6 分钟），建议 CI 中按需开启（--no-ragas 可关）。
2. 个别样本 LLM-judge 超时（当前 38 样本约 1 个），超时已被忽略；若超时率升高可调大 RunConfig.timeout。
3. answer_relevancy 依赖 embedding，若未来切本地模型需同步替换 embeddings 配置。