# 黄金评测报告

- 数据集版本：golden-v1
- 数据集哈希：`a11c79d0dce7fb951b6f2224a4e6b67d40ea70905f1c383acb12e68f40fccd52`
- Git 提交：`unknown`
- 运行模式：真实模型
- 开始时间：2026-12-13T17:33:15.676849+00:00
- 结束时间：2026-12-13T17:43:18.751512+00:00
- 样例数：60

## 汇总指标

| 指标 | 值 |
| --- | --- |
| route_accuracy | 0.8167 |
| case_hit_rate | 1.0 |
| chunk_hit_rate | 1.0 |
| hit_at_3 | 0.65 |
| recall_at_5 | 0.6304 |
| mrr | 0.5792 |
| evidence_id_hit_rate | 1.0 |
| no_result_accuracy | 0.8667 |
| required_fact_coverage | 0.9355 |
| citation_support_rate | 1.0 |
| abstention_accuracy | 1.0 |
| forbidden_claim_count | 0.0 |
| evidence_id_scoped_count | 46.0 |

## 失败样例

| 样例 | 类别 | 期望路由 | 实际路由 | 期望个例 | 实际个例 | 错误 |
| --- | --- | --- | --- | --- | --- | --- |
| golden-v1-mt-003 | 多轮 | agent_loop | hybrid | 2025-07-03 | 2025-07-03,2025-06-02,2025-02-01,2025-05-05 |  |
| golden-v1-mt-004 | 多轮 | agent_loop | hybrid | 2025-07-06 | 2025-07-06,2025-07-05 |  |
| golden-v1-fault-001 | 故障 | agent_loop | structured_cases |  |  |  |
| golden-v1-sim-005 | 相似 | similar_cases | agent_loop |  | 2025-04-03,2025-05-01,2025-03-02,2025-01-03,2025-03-01,2025-07-06,2025-02-02,2025-04-01,2025-02-01,2025-07-05,2025-07-04,2025-07-03,2025-07-02,2025-07-01,2025-06-02,2025-06-01,2025-05-05,2025-05-02 |  |
| golden-v1-sim-008 | 相似 | structured_cases | agent_loop |  | 2025-07-04,2025-07-03,2025-07-02,2025-07-01,2025-06-02,2025-06-01,2025-05-05,2025-05-03,2025-05-02,2025-05-01,2025-04-03,2025-04-02,2025-04-01,2025-03-03,2025-03-01,2025-02-01,2025-01-03,2025-01-02,2025-01-01 |  |
| golden-v1-mt-005 | 多轮 | agent_loop | hybrid | 2025-07-03 | 2025-04-01,2025-05-04,2025-07-02,2025-05-05,2025-02-02,2025-07-03 |  |
| golden-v1-mt-007 | 多轮 | agent_loop | structured_cases | 2025-02-01 | 2025-03-03,2025-03-02,2025-03-01,2025-02-01,2025-01-03,2025-01-02,2025-01-01 |  |
| golden-v1-mt-010 | 多轮 | agent_loop | hybrid | 2025-07-05,2025-07-06 | 2025-07-06 |  |
| golden-v1-fault-003 | 故障 | agent_loop | structured_cases |  |  |  |
| golden-v1-fault-005 | 故障 | agent_loop | structured_cases |  |  |  |
| golden-v1-fault-006 | 故障 | general_chat |  |  |  |  |
