# 2026-11-11 重建分支后续推进路线（Builder 之后）

> 分支：`codex/rebuild`　参照基准：`codex/evaluation-optimization`（最新版）
> 前置文档：
> - `DEV-DOC/2026-11-10-data-architecture-design.md`（第 8 节 6 个实施阶段）
> - `DEV-DOC/2026-11-10-storage-layer-design.md`（第 12~15 节）
> - `DEV-DOC/2026-11-11-full-build-verification.md`（全量构建结果）
> - 旧分支《企业化过渡实施方案.md》（三个阶段的工作包与验收门槛）

本文回答一个问题：**数据库构建完成之后，`codex/rebuild` 分支该按什么顺序继续。**

---

## 0. 一句话结论

Builder 之后**先做“检索层 + 问答主链路的垂直切片”**，而不是先做企业化的身份/权限。

原因：旧分支的“企业化三阶段”是在**一套已经能回答问题的系统**之上做工程化加固；当前重建分支只完成了数据底座，运行时还没跑通。所以正确的顺序是：

1. 先让“结构化过滤 + 向量召回 + 意图路由 + 流式回答”端到端可用（垂直切片）；
2. 再按《企业化过渡实施方案》的三阶段依次加固；
3. 最后做评测回归，对照 `codex/evaluation-optimization` 的真实模型指标验收。

每个阶段都必须产出**可运行、可验证的垂直切片**，不能先堆基础设施再统一接入（企业化方案全局约束第 10 条）。

---

## 1. 当前基线

| 项 | 状态 |
|---|---|
| 领域层（taxonomy/models/parsing/chunking/metrics） | ✅ 已完成 |
| 存储层（PG Schema + 种子 + Milvus collection + 对象存储 bucket） | ✅ 已完成 |
| Builder（PDF → PG → Milvus chunk 向量 → SeaweedFS 图片） | ✅ 已完成，7 份 PDF 全量入库 |
| 检索层（结构化过滤 + 混合召回 + RRF + 相似个例） | ✅ 核心链路已完成 |
| API 与问答 Agent（普通接口 + SSE + 引用校验） | ✅ 核心链路已完成 |
| 评测回归 | 🟡 5 题问答冒烟达到 100%；100 题 chunk 检索与 RAGAS 已完成 |
| 企业化三阶段 | ⬜ 未开始 |

### 1.1 Builder 阶段遗留的收尾项（建议在进入检索层前或并行完成）

这些是“数据底座”内部的缺口，不阻塞主链路，但应在进入问答前定稿：

1. `case_embedding` 已完成 24 个个例画像向量构建，并用于参照个例相似检索；
2. `metric_review` 表已建，但未自动生成人工复核清单（语义边界指标、低置信关联）；
3. `DEV-DOC/2026-11-11-image-type-review.md` 中 `low/medium` 置信图片待人工确认；
4. 图片-灾种映射对泛化图件较宽（445 条），建议先定“哪些图只挂主灾种”的规则。

建议：收尾项 2~4 走人工清单，不阻塞运行期链路推进。

---

## 2. 总体顺序对齐表

把重建分支的 6 个实施阶段与旧分支“企业化三阶段”对齐：

| 重建分支阶段（data-architecture §8） | 对应企业化三阶段 | 当前状态 |
|---|---|---|
| 1 领域层 | 前置基础 | ✅ |
| 2 存储层 | 前置基础（部分对应第一阶段基础设施） | ✅ |
| 3 Builder | 前置基础 | ✅ |
| 4 检索层 | 第二阶段“企业化运行时”的前半段 | ✅ 核心完成，qwen3-rerank 已接入 |
| 5 API 与问答 Agent | 第二阶段“企业化运行时”的后半段 | 🟡 普通/SSE 主链路完成，多轮与前端待接 |
| 6 评测回归 | 贯穿第二阶段 + 第三阶段 | 🟡 5 题问答冒烟、100 题检索/RAGAS 已完成，路由与拒答黄金集待扩展 |
| —— | 第一阶段：身份、数据归属与可重复运行 | ⬜（基础设施已有，缺 Auth/会话/迁移） |
| —— | 第三阶段：可靠性、安全与交付闭环 | ⬜ |

注意：企业化第一阶段虽然编号在前，但重建分支必须先有“能回答问题的运行时”，再回补身份与数据归属；否则会把 Auth 建在一个还没跑通问答的空壳上。

---

## 3. 阶段 A：检索层（核心已完成）

目标：让 `chunk_embedding` 能被检索，并支持 PG 结构化过滤。

### 3.1 拆解

| 步骤 | 内容 | 对标旧分支代码 |
|---|---|---|
| A1 | Milvus 混合检索适配器：dense + BM25 稀疏 + RRF 融合，按 `case_id/case_code` 过滤 | `services/vector/milvus_document_store.py`、`services/vector/contracts.py`、`services/vector/factory.py` |
| A2 | PG 结构化查询仓库：灾种家族展开、区域别名展开、时间窗、指标阈值过滤 → `case_id` 白名单 | `services/query/structured_query.py`、`agents/query_intent/knowledge.py` |
| A3 | 检索编排：先 PG 白名单，再 Milvus 召回，融合排序，输出带 `chunk_id` 的候选证据 | `services/query/document_retrieval.py`、`services/query/evidence_window.py` |
| A4 | 模型客户端：chat / embedding / rerank（DashScope OpenAI 兼容） | chat、embedding、rerank 均已完成 |

### 3.2 验收

- ✅ 给定“灾种 + 区域 + 时间 + 指标”结构化条件，能从 PG 得到正确的 `case_id`；
- ✅ 给定自然语言问题，能从 Milvus 召回相关 `chunk_id`，并且过滤条件生效；
- ✅ 稠密、稀疏两路检索都能返回结果，RRF 融合可复现；
- ✅ 参照个例画像向量支持 `case_embedding` 相似检索；
- ✅ 100 条真实 chunk 黄金问题已完成 `hit@3 / hit@5 / recall@5 / MRR` 与 RAGAS 评估。

---

## 4. 阶段 B：API 与问答 Agent（核心已完成）

目标：让系统能“问一句、回一句”，并把检索证据带进回答。

### 4.1 拆解

| 步骤 | 内容 | 对标旧分支代码 |
|---|---|---|
| B1 | 意图识别与路由：结构化查询 / 文档 RAG / 相似个例 / 统计 / 澄清 / 拒答 | `agents/query_intent/agent.py`、`agents/query_intent/schemas.py`、`agents/unified_chat/routing.py` |
| B2 | 统一编排与流式事件：任务拆分、检索、生成、进度 | `agents/unified_chat/orchestrator.py`、`runtime.py`、`stream_events.py` |
| B3 | 回答生成与证据引用：文档问答、结构化事实注入 | `services/query/document_answer.py`、`document_qa.py`、`structured_facts.py` |
| B4 | FastAPI 应用工厂 + 服务组合根 + SSE 入口 | `main.py`、`services/container.py`、`api/routes/*`、`api/dependencies.py` |
| B5 | 最小前端可对话（复用旧前端页面或最简页面） | 旧分支 `frontend/` |

### 4.2 验收

- ✅ `/api/query` 与 `/api/query/stream` 已可用；
- ✅ 路由、检索、统计、RAG、相似匹配、无结果拒答已有自动化冒烟覆盖；
- ✅ 回答引用可回查 `chunk_id/source_text`，未知引用触发严格重试；
- ✅ 模型不可用时能降级返回结构化证据或明确“无答案”；
- ⬜ 多轮会话与最小前端尚未接入。

> 阶段 B 完成即形成**第一个完整垂直切片**，之后企业化三阶段才有落点。

---

## 5. 阶段 C：企业化第一阶段 —— 身份、数据归属与可重复运行

对应《企业化过渡实施方案》第一阶段。

### 5.1 拆解

| 工作包 | 内容 | 对标旧分支 |
|---|---|---|
| C1 身份与数据隔离 | `users`、`sessions`、`messages`、`agent_runs` 等 PG 模型；注册/登录/刷新/登出 | `db/models.py`、`api/routes/auth.py`、`security/*` |
| C2 PostgreSQL 权威 + Redis 降级 | 会话/消息以 PG 为权威，Redis 只做短期上下文 | `db/session.py`、`cache/context_cache.py`、`services/session_store.py` |
| C3 可重复运行 | 后端 Dockerfile + Compose + migrate 服务 + 健康检查 | `compose.yaml`、`docker/`、`db/` |
| C4 资源所有权校验 | 会话/消息/反馈/分享都校验 `current_user.user_id` | `api/dependencies.py`、`repositories/*` |

### 5.2 验收

- 一套命令 `docker compose up -d` 启动并迁移；
- 未登录访问业务接口返回 401，跨用户访问返回 404；
- 停掉 Redis 后历史会话不丢、只降速。

---

## 6. 阶段 D：企业化第二阶段 —— 企业化运行时

对应《企业化过渡实施方案》第二阶段，且与重建分支“检索层/API/评测回归”深度重叠。

### 6.1 拆解

| 工作包 | 内容 | 对标旧分支 |
|---|---|---|
| D1 黄金评测 Harness | 版本化数据集 + 离线夹具/真实模型双执行器 + 指标计算与门禁 | `evals/runners/*`、`evals/metrics/*`、`evals/schemas/*`、`evals/datasets/golden_v1.5.json` |
| D2 Agent 预算与取消 | 每轮预算、工具白名单、超时与取消 | `agents/unified_chat/runtime.py`、`orchestrator.py` |
| D3 可观测性 | OpenTelemetry Trace / 指标 / 结构化日志与脱敏 | `observability/*` |
| D4 Milvus 混合检索与长期记忆 | 文档混合检索 + 记忆向量 + 过滤 | `services/vector/milvus_document_store.py`、`milvus_memory_store.py`、`memory_service.py` |

### 6.2 验收（建议直接沿用旧分支真实模型门禁）

| 指标 | 旧分支实测 | 门禁 |
|---|---:|---:|
| route_accuracy | 98.33% | ≥70% |
| hit_at_3 | 90.00% | ≥75% |
| evidence_id_hit_rate | 100.00% | ≥85% |
| required_fact_coverage | 94.14% | ≥65% |
| citation_support_rate | 100% | =100% |
| abstention_accuracy | 100.00% | ≥95% |

重建分支不需要立刻追平这些数字，但应把同一套指标与门禁跑起来，先建立可回归基线。

---

## 7. 阶段 E：企业化第三阶段 —— 可靠性、安全与交付闭环

对应《企业化过渡实施方案》第三阶段 P3-01 ~ P3-07。

### 7.1 拆解

| 工作包 | 内容 | 对标旧分支 |
|---|---|---|
| E1 降级熔断 | Chat/Embedding/Rerank/PG/Redis/向量库超时、重试、熔断与固定降级链 | `core/resilience/*` |
| E2 幂等/取消/重放 | 幂等键、SSE 断开取消、失败任务重放、`partial` 标记 | `services/query/idempotency.py`、`run_replay.py` |
| E3 备份恢复演练 | `pg_dump` 备份/恢复、行数校验、Milvus 重建 | `scripts/`、`docs/operations/` |
| E4 安全边界 | CORS 白名单、限流、上传校验、提示注入防护、日志脱敏、分享过期撤销 | `security/rate_limit.py`、`api/middleware/*` |
| E5 CI 质量门禁 | Ruff、Mypy、ESLint/Prettier、分阶段 CI | `.github/workflows/*` |
| E6 运维证据 | 健康/就绪、Prometheus 指标、压测、日志轮转、单机运行手册 | `observability/*`、`docs/` |

### 7.2 验收

- 每个外部依赖都有故障注入测试；
- 重复请求、取消、重放不产生重复数据；
- 备份恢复后核心表行数与备份一致；
- CI 对类型错误、跨用户访问、评测回退报红。

---

## 8. 推荐推进节奏（里程碑）

| 里程碑 | 内容 | 判断是否进入下一阶段 |
|---|---|---|
| M0 | Builder 收尾（case_embedding 已完成，人工复核待做） | 24 个过程、24 个画像向量、204 张图、166 块可查 |
| M1 | 检索层（阶段 A） | ✅ PG 白名单 + Milvus 混合召回 + 相似个例可复现 |
| M2 | 问答主链路（阶段 B） | 🟡 普通/SSE 与引用校验已通，多轮与前端待接 |
| M3 | 企业化第一阶段（阶段 C） | 登录、数据隔离、一键启动 |
| M4 | 企业化第二阶段（阶段 D） | 评测 Harness + 门禁 + 可观测 + 记忆 |
| M5 | 企业化第三阶段（阶段 E） | 降级/备份/安全/CI/压测闭环 |
| M6 | 最终回归 | 对照 `evaluation-optimization` 真实模型指标验收 |

---

## 9. 明确“不做”的范围

沿用旧分支企业化方案的取舍，避免过度工程：

- 不引入 Kubernetes、Kafka、独立微服务集群；
- 不做真实高可用/多副本部署；
- 不做 SSO / 企业级目录集成（首期本地账号）；
- 不把 Redis 当作历史消息唯一来源，不把向量库当作业务事实权威；
- 不重写旧分支中与“无外部调用方”相关的兼容链路。

---

## 10. 下一步建议（具体到文件）

运行期核心链路已经打通，下一轮优先补质量和企业化边界：

1. 扩展 `backend/evals/runtime_smoke.json` 为正式黄金集，覆盖路由、RAG、统计、相似、多轮、拒答六类；
2. 在 `scripts/evaluate_runtime.py` 增加完整检索指标（hit@3、recall@5、abstention accuracy）；
3. 按 `DEV-DOC/evaluation/02-runtime-ragas-retrieval-evaluation.md` 的边界，继续扩充人工改写和 hard negative 检索集；
4. 为 SSE 增加引用缓冲校验、断连取消与幂等键；
5. 进入阶段 C：用户、会话、消息、权限和 Redis 降级。
