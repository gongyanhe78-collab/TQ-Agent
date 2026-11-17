# 黄金评测报告

- 数据集版本：golden-v1
- 数据集哈希：`e96db98df09fce548f3d35b5db201d2dd8420d1616df95d730ed5d272a3bc8bc`
- Git 提交：`c96299a`
- 运行模式：离线夹具
- 开始时间：2026-11-16T15:27:36.389207+00:00
- 结束时间：2026-11-16T15:27:36.391210+00:00
- 样例数：60

## 汇总指标

| 指标 | 值 |
| --- | --- |
| route_accuracy | 0.0 |
| case_hit_rate | 0.15 |
| chunk_hit_rate | 0.6333 |
| hit_at_3 | 0.15 |
| recall_at_5 | 0.15 |
| mrr | 0.15 |
| evidence_id_hit_rate | 0.0 |
| no_result_accuracy | 0.15 |
| required_fact_coverage | 0.0 |
| citation_support_rate | 1.0 |
| abstention_accuracy | 1.0 |
| forbidden_claim_count | 0.0 |

## 失败样例

| 样例 | 类别 | 期望路由 | 实际路由 | 期望个例 | 实际个例 | 错误 |
| --- | --- | --- | --- | --- | --- | --- |
| golden-v1-route-001 | 路由 | agent_loop | clarify | 2025-01-01,2025-01-02,2025-01-03,2025-02-01,2025-02-02,2025-03-01,2025-03-02,2025-03-03,2025-04-01,2025-04-02,2025-04-03,2025-05-01,2025-05-02,2025-05-03,2025-05-04,2025-05-05,2025-06-01,2025-06-02,2025-07-01,2025-07-02,2025-07-03,2025-07-04,2025-07-05,2025-07-06 |  |  |
| golden-v1-route-002 | 路由 | structured_cases | clarify | 2025-07-03 |  |  |
| golden-v1-route-003 | 路由 | similar_cases | clarify | 2025-07-01,2025-07-02,2025-07-04,2025-05-05,2025-06-02 |  |  |
| golden-v1-route-004 | 路由 | hybrid | clarify | 2025-07-03 |  |  |
| golden-v1-ret-001 | 检索 | hybrid | clarify | 2025-02-01 |  |  |
| golden-v1-ret-002 | 检索 | hybrid | clarify | 2025-01-03 |  |  |
| golden-v1-ret-003 | 检索 | structured_cases | clarify | 2025-07-01 |  |  |
| golden-v1-ret-004 | 检索 | structured_cases | clarify | 2025-05-01 |  |  |
| golden-v1-ret-005 | 检索 | hybrid | clarify | 2025-06-01 |  |  |
| golden-v1-ret-006 | 检索 | hybrid | clarify | 2025-04-01 |  |  |
| golden-v1-stat-001 | 统计 | structured_cases | clarify | 2025-01-01,2025-01-02,2025-01-03 |  |  |
| golden-v1-stat-002 | 统计 | structured_cases | clarify | 2025-07-01,2025-07-02,2025-07-03,2025-07-04,2025-07-05,2025-07-06 |  |  |
| golden-v1-stat-003 | 统计 | structured_cases | clarify | 2025-01-01,2025-01-02,2025-01-03,2025-02-01,2025-02-02,2025-03-01,2025-03-02,2025-03-03 |  |  |
| golden-v1-stat-004 | 统计 | structured_cases | clarify | 2025-01-01,2025-01-02,2025-01-03,2025-02-01,2025-02-02,2025-03-01,2025-03-02,2025-03-03,2025-04-01,2025-04-02,2025-04-03,2025-05-01,2025-05-02,2025-05-03,2025-05-04,2025-05-05,2025-06-01,2025-06-02 |  |  |
| golden-v1-rag-001 | RAG | agent_loop | clarify | 2025-07-03 |  |  |
| golden-v1-rag-002 | RAG | agent_loop | clarify | 2025-01-03 |  |  |
| golden-v1-rag-003 | RAG | agent_loop | clarify | 2025-02-01 |  |  |
| golden-v1-rag-004 | RAG | agent_loop | clarify | 2025-07-04 |  |  |
| golden-v1-rag-005 | RAG | hybrid | clarify | 2025-06-02 |  |  |
| golden-v1-rag-006 | RAG | agent_loop | clarify | 2025-05-03 |  |  |
| golden-v1-sim-001 | 相似 | similar_cases | clarify | 2025-07-01,2025-07-02,2025-07-04 |  |  |
| golden-v1-sim-002 | 相似 | similar_cases | clarify |  |  |  |
| golden-v1-sim-003 | 相似 | similar_cases | clarify | 2025-05-01 |  |  |
| golden-v1-sim-004 | 相似 | similar_cases | clarify | 2025-01-03 |  |  |
| golden-v1-mt-001 | 多轮 | agent_loop | clarify | 2025-02-01 |  |  |
| golden-v1-mt-002 | 多轮 | agent_loop | clarify | 2025-01-01,2025-01-02,2025-01-03,2025-02-01,2025-02-02,2025-03-01,2025-03-02,2025-03-03 |  |  |
| golden-v1-mt-003 | 多轮 | agent_loop | clarify | 2025-07-03 |  |  |
| golden-v1-mt-004 | 多轮 | agent_loop | clarify | 2025-07-06 |  |  |
| golden-v1-fault-001 | 故障 | agent_loop | clarify |  |  |  |
| golden-v1-fault-002 | 故障 | agent_loop | clarify |  |  |  |
| golden-v1-route-005 | 路由 | structured_cases | clarify | 2025-05-04 |  |  |
| golden-v1-route-006 | 路由 | hybrid | clarify | 2025-03-02 |  |  |
| golden-v1-ret-007 | 检索 | hybrid | clarify | 2025-03-03 |  |  |
| golden-v1-ret-008 | 检索 | hybrid | clarify | 2025-04-02 |  |  |
| golden-v1-ret-009 | 检索 | hybrid | clarify | 2025-04-03 |  |  |
| golden-v1-ret-010 | 检索 | hybrid | clarify | 2025-05-01 |  |  |
| golden-v1-ret-011 | 检索 | hybrid | clarify | 2025-05-05 |  |  |
| golden-v1-ret-012 | 检索 | hybrid | clarify | 2025-07-05 |  |  |
| golden-v1-stat-005 | 统计 | structured_cases | clarify | 2025-04-01,2025-04-02,2025-04-03 |  |  |
| golden-v1-stat-006 | 统计 | structured_cases | clarify | 2025-05-01,2025-05-02,2025-05-03,2025-05-04,2025-05-05 |  |  |
| golden-v1-stat-007 | 统计 | structured_cases | clarify | 2025-07-05,2025-07-06 |  |  |
| golden-v1-stat-008 | 统计 | agent_loop | clarify | 2025-03-01,2025-03-02,2025-03-03,2025-04-01,2025-04-02,2025-04-03,2025-05-01,2025-05-02,2025-05-03,2025-05-04,2025-05-05 |  |  |
| golden-v1-rag-007 | RAG | agent_loop | clarify | 2025-01-02 |  |  |
| golden-v1-rag-008 | RAG | agent_loop | clarify | 2025-03-01 |  |  |
| golden-v1-rag-009 | RAG | agent_loop | clarify | 2025-06-01 |  |  |
| golden-v1-rag-010 | RAG | agent_loop | clarify | 2025-07-05 |  |  |
| golden-v1-sim-005 | 相似 | similar_cases | clarify |  |  |  |
| golden-v1-sim-006 | 相似 | similar_cases | clarify | 2025-06-02 |  |  |
| golden-v1-sim-007 | 相似 | similar_cases | clarify | 2025-04-01 |  |  |
| golden-v1-sim-008 | 相似 | similar_cases | clarify |  |  |  |
| golden-v1-mt-005 | 多轮 | agent_loop | clarify | 2025-07-03 |  |  |
| golden-v1-mt-006 | 多轮 | agent_loop | clarify | 2025-07-04 |  |  |
| golden-v1-mt-007 | 多轮 | agent_loop | clarify | 2025-02-01 |  |  |
| golden-v1-mt-008 | 多轮 | agent_loop | clarify | 2025-05-02 |  |  |
| golden-v1-mt-009 | 多轮 | agent_loop | clarify | 2025-01-01 |  |  |
| golden-v1-mt-010 | 多轮 | agent_loop | clarify | 2025-07-05,2025-07-06 |  |  |
| golden-v1-fault-003 | 故障 | agent_loop | clarify |  |  |  |
| golden-v1-fault-004 | 故障 | agent_loop | clarify |  |  |  |
| golden-v1-fault-005 | 故障 | agent_loop | clarify |  |  |  |
| golden-v1-fault-006 | 故障 | general_chat | clarify |  |  |  |
