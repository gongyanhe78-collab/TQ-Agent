# 黄金评测报告

- 数据集版本：golden-v1
- 数据集哈希：`4760405c5a582ba8fbd6a9e2ccf362d320a3fb7de05cbd671da5a6840d96f0c2`
- Git 提交：`c96299a`
- 运行模式：真实模型
- 开始时间：2026-11-16T15:42:47.646883+00:00
- 结束时间：2026-11-16T15:43:07.417864+00:00
- 样例数：60

## 汇总指标

| 指标 | 值 |
| --- | --- |
| route_accuracy | 0.9333 |
| case_hit_rate | 1.0 |
| chunk_hit_rate | 0.6333 |
| hit_at_3 | 0.5 |
| recall_at_5 | 0.4672 |
| mrr | 0.4736 |
| evidence_id_hit_rate | N/A（运行期响应未暴露 chunk_id） |
| no_result_accuracy | 0.95 |
| required_fact_coverage | 0.6774 |
| citation_support_rate | 1.0 |
| abstention_accuracy | 1.0 |
| forbidden_claim_count | 0.0 |
| evidence_id_scoped_count | 0.0 |

> 说明：当前 Supervisor 运行期响应未返回 chunk_id，`evidence_id_hit_rate` 无可评估样本；chunk 检索质量继续由`backend/evals/retrieval_golden_100.json` 的离线检索指标评估。

## 失败样例

| 样例 | 类别 | 期望路由 | 实际路由 | 期望个例 | 实际个例 | 错误 |
| --- | --- | --- | --- | --- | --- | --- |
| golden-v1-mt-004 | 多轮 | agent_loop | hybrid | 2025-07-06 | 2025-07-06,2025-07-05 |  |
| golden-v1-sim-005 | 相似 | similar_cases | agent_loop |  | 2025-07-04,2025-07-03,2025-07-02,2025-07-01,2025-06-02,2025-06-01,2025-05-05,2025-05-02 |  |
| golden-v1-mt-007 | 多轮 | agent_loop | structured_cases | 2025-02-01 | 2025-03-03,2025-03-02,2025-03-01,2025-02-01,2025-01-03,2025-01-02,2025-01-01 |  |
| golden-v1-mt-010 | 多轮 | agent_loop | hybrid | 2025-07-05,2025-07-06 | 2025-07-06,2025-07-05 |  |
