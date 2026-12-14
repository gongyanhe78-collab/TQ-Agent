# 容量报告模板（阶段11：压测与容量规划）

> 日期：{date}
> 部署形态：Docker Compose 单机（postgres + milvus + redis + seaweedfs + api + frontend）
> 压测工具：Locust headless

## 1. 压测配置

| 项 | 值 |
| --- | --- |
| 并发用户数 | {users} |
| 峰值并发（-r） | {concurrency} |
| 时长（秒） | {seconds} |
| 目标地址 | {host} |
| 模型 | {model} |

## 2. 结果指标

| 指标 | 值 |
| --- | --- |
| 总请求数 | {total_requests} |
| QPS | {qps} |
| p50 延迟（ms） | {p50} |
| p95 延迟（ms） | {p95} |
| p99 延迟（ms） | {p99} |
| 首字延迟 p95（ms，SSE） | {ttfb_p95} |
| 错误率 | {error_rate} |
| 429（限流）占比 | {rate_limited} |

## 3. 资源使用（压测期间采样）

| 容器 | CPU% | 内存 |
| --- | --- | --- |
| api | {api_cpu} | {api_mem} |
| postgres | {pg_cpu} | {pg_mem} |
| milvus | {milvus_cpu} | {milvus_mem} |

## 4. 瓶颈与结论

- 当前部署形态容量上限：{conclusion}
- 主要瓶颈：{bottleneck}

## 5. SLA 建议

- 建议并发上限：{sla_concurrency}
- 建议 SLA：{sla}

## 6. 扩容建议

{scale_advice}
