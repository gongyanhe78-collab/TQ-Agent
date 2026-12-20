# ⛈️ 山西省气象灾害个例智能问答系统

面向山西省气象灾害历史个例的智能问答与研判平台，采用 **FastAPI + Vue 3** 构建，覆盖离线 PDF 知识构建、RAG/Agent 问答、相似个例匹配、会话协作、长期记忆、企业级治理与黄金评测。

当前分支为 `codex/rebuild`，功能参照基准分支 `codex/evaluation-optimization`，设计说明与验证记录统一保存在 `DEV-DOC/`。

## ☀️ 核心能力

- 🧠 **智能问答**：统一入口支持普通与 SSE 流式回答，基于 Supervisor + Deep Agents harness 编排 PG、Milvus、图件与相似个例子 Agent，回答附证据引用并与证据做一致性校验。
- 🗃️ **受约束 PostgreSQL 查询（非自由 Text-to-SQL）**：问题先由确定性意图规则解析为 `QueryIntent` / `QueryFilters`，再映射为参数化查询 DSL（`pg_find_cases`、`pg_count_cases`），不生成和执行自由 SQL。
- 🌐 **开放域联网搜索**：知识库相关性判定后按需触发联网搜索，支持多目标搜索与 `write_todos` 规划，由 `WEB_SEARCH_ENABLED` 开关控制。
- 🔍 **混合检索**：Milvus 稠密 + 稀疏向量混合检索（RRF + 可选 rerank），支持个例白名单、文本块溯源与站点级数值校验。
- 🎯 **相似个例匹配**：输入新灾害过程后执行规则召回、语义精排、LLM 近分重排与证据组织，固定返回 Top3 个例、参考经验、关键差异与综合预报提示。
- 💬 **多轮会话与消息操作**：会话/消息/Agent 运行记录持久化，支持反馈、问题上报、反馈引导归一化、不可变分享快照、匿名只读共享页与单条回答 PDF 导出。
- 🧠 **长期记忆与用户画像**：PostgreSQL 作为权威事实，Milvus 保存可重建记忆索引，Redis 缓存画像文本；支持结构化画像字段与画像提取游标。
- 🛡️ **企业级治理**：JWT 登录与用户隔离、RBAC 管理员后台、审计日志、Prompt 版本管理与 A/B 灰度、动态配置、限流、每日配额、成本保护、熔断降级、内容安全与可选 MCP 工具。
- 📈 **可观测性与评测**：Langfuse 链路追踪、Prometheus 指标、Grafana 面板、Alertmanager 告警；黄金评测集、Ragas 指标、门禁/基线/趋势记录、评测结果落库 `eval_runs` 与 Locust 压测。
- 📄 **离线知识构建**：从 `resource/` 下 PDF 抽取个例、指标、文本块、图片与灾种映射，写入 PostgreSQL / Milvus / 对象存储。

## 🗄️ 存储与访问方式

| 存储 | 内容 | 访问方式 |
|---|---|---|
| PostgreSQL | 个例事实、文本块、图片元数据、用户/会话/记忆/反馈/评测/审计/Prompt/动态配置 | 个例事实查询走 `storage/postgres/` 的 `psycopg` 参数化查询；平台业务数据走 `db/` 的 SQLAlchemy 2.0 ORM |
| Milvus 2.5 | 个例向量、文本块稠密/稀疏向量、长期记忆向量 | `pymilvus`，应用层封装在 `storage/milvus/` 与 `services/vector/` |
| 对象存储 | 图件与快照 | S3 API（本地 Compose 使用 SeaweedFS，`storage/minio/` 客户端） |
| Redis | 会话写缓冲、画像缓存、幂等/限流/配额、相似个例缓存 | `redis` 客户端封装在 `storage/redis/` |
| DashScope | Chat / Embedding / Rerank 云模型 | `services/model_client/`，可通过 `.env` 切换模型与端点 |
| ClickHouse | Langfuse 事件/分析存储（ReplicatedMergeTree） | `infra/clickhouse/` 配置，随 Compose 自动拉起 |
| ZooKeeper | ClickHouse 集群协调服务 | 随 Compose 自动拉起 |

说明：平台业务数据与个例事实数据分属不同访问路径，但共用同一个 PostgreSQL 实例；`db/` 与 `storage/postgres/` 不要合并。

## 🏗️ 总体架构

```text
Vue 3 + Vite / Nginx（/api 同源代理）
                |
FastAPI（api/routes）
                |
Services 容器（services/container.py）
   ├─ agents/supervisor        Supervisor 入口、流式编排、Deep Agents 调度
   │    └─ agents/harness      Deep Agents 工厂、子 Agent 规格、运行期工具、A/B 路由
   ├─ agents/smart_case_match  相似个例匹配图（召回→精排→选择→合成）
   ├─ agents/pg_agent / milvus_agent / object_agent / tools
   ├─ services/query           意图解析、检索、证据、问答合成与答案校验
   ├─ services/memory_service  长期记忆与画像缓存
   ├─ services/report_export   报告 HTML / PDF 导出与共享页
   └─ services/prompt_registry / feedback / web / vector
                |
PostgreSQL / Milvus / SeaweedFS / Redis / Langfuse / Prometheus / Grafana / Alertmanager
```

## 📁 目录结构

```text
backend/
  app/
    api/routes/           auth、query、sessions、message_actions、shares、reports、
                          memories、admin、admin_metrics、admin_configs、prompts
    agents/
      supervisor/         agent.py 门面、turn_flow / agent_loop / deep_path / general /
                          compact / prompts / extraction / events / memory
      smart_case_match/   agent、router、schemas、llm/、matching/、workflow/、infrastructure/
      harness/            deep_agents_runtime.py 兼容门面、runtime_tools、subagent_specs、
                          factory、ab_router、流式/取消/重复调用守卫中间件
      pg_agent/ milvus_agent/ object_agent/ tools/ protocol/
    builder/              PDF 解析、个例与图片抽取、指标审阅、向量入库
    core/                 配置、Langfuse、请求级配置上下文
    db/                   SQLAlchemy 引擎/模型、会话仓储、反馈/分享 Mixin、
                          记忆仓储与画像 Mixin、评测仓储、序列化工具
    domain/               灾害契约、别名、边界解析、LLM 传输公共函数
    observability/        日志、指标、审计、HTTP 中间件
    security/             密码、JWT、RBAC、限流、熔断、内容安全
    services/             container、query/、model_client/、memory、profile、feedback、
                          report_export/、vector/、web/、prompt_registry
    storage/
      postgres/           psycopg 个例事实/查询/写入仓储
      milvus/ minio/ redis/
    prompts/              内置 Prompt 种子
  evals/                  黄金评测 CLI、真实执行器、落库记录、数据集加载、
                          runners、metrics（含 Ragas）、reports
  migrations/             Alembic 迁移（0001~0012）
  tests/                  unit / integration / fixtures
frontend/src/             Vue 3 聊天页、管理后台、认证与记忆管理组件
scripts/                  数据构建、存储初始化、评测门禁、运维与压测脚本
scripts/mcp_servers/        MCP 演示服务（time_server.py，配合 scripts/mcp_smoke.py）
docker/                   后端/前端 Dockerfile、迁移入口、Nginx 配置
DEV-DOC/                  设计文档与实现/验证记录
  eval_data/              黄金评测数据集与清单（golden_v1.json 等）
  evaluation/              评测方案、Ragas/LLM-judge 报告与趋势
infra/                      ClickHouse 配置（zookeeper.xml / settings.xml）
observability/              Prometheus / Grafana / Alertmanager 配置
.github/workflows/          CI 流水线（ci.yml：lint → 单测 → 构建 → 冒烟 → 可选评测）
resource/                 原始 PDF 资产（未纳入 git）
```

## 🚀 快速开始

### 1. ⚙️ 准备环境变量

在项目根目录准备 `.env`（Compose 会自动读取，切勿提交到 git）。主要配置分组：

- 数据库与中间件：`POSTGRES_*`、`MILVUS_URI`、`REDIS_URL`、`MINIO_*`
- 模型：`DASHSCOPE_API_KEY`、`DASHSCOPE_CHAT_MODEL`、`DASHSCOPE_SUPERVISOR_MODEL`、`DASHSCOPE_EMBEDDING_MODEL`、`DASHSCOPE_RERANK_MODEL`、`DASHSCOPE_RERANK_ENDPOINT`、`RERANK_ENABLED`、`WEB_SEARCH_ENABLED`
- 认证：`AUTH_ENABLED`、`AUTH_JWT_SECRET`（生产必须覆盖，长度至少 32 字符）
- 可观测性：`LANGFUSE_*`（含 `LANGFUSE_CLICKHOUSE_PASSWORD`、`LANGFUSE_INIT_*`、`LANGFUSE_NEXTAUTH_SECRET`）、`PROMETHEUS_URL`、`ALERTMANAGER_URL`、`PROMETHEUS_PORT`、`GRAFANA_PORT`、`ALERTMANAGER_PORT`、`GRAFANA_ADMIN_USER`、`GRAFANA_ADMIN_PASSWORD`
- 企业能力开关：`RATE_LIMIT_PER_MINUTE`、`TOKEN_QUOTA_DAILY_PER_USER`、`COST_OVER_LIMIT_ACTION`、`CONTENT_SAFETY_ENABLED`、`CONTENT_SAFETY_ACTION`、`PROMPT_REGISTRY_ENABLED`、`PROMPT_DEFAULT_VERSION`、`CIRCUIT_BREAKER_FAIL_THRESHOLD`、`CIRCUIT_BREAKER_OPEN_SECONDS`、`CIRCUIT_BREAKER_HALF_OPEN_MAX`、`DYNAMIC_CONFIG_ENABLED`、`MCP_ENABLED`、`MCP_SERVERS_PATH`、`MEMORY_EXTRACT_ENABLED`、`MEMORY_EXTRACT_MODEL`、`MEMORY_EXTRACT_MIN_CONFIDENCE`、`MEMORY_EXTRACT_DEFAULT_STATUS`、`MEMORY_EXTRACT_LOW_CONFIDENCE`、`MEMORY_EXTRACT_IDLE_SECONDS`、`MEMORY_EXTRACT_BATCH_LIMIT`、`AUDIT_LOG_ENABLED`、`AUDIT_LOG_RETENTION_DAYS`
- 评测：`EVAL_DATASET`、`EVAL_REPORT_DIR`、`EVAL_RECORD_DB`、`EVAL_GIT_COMMIT`
- 服务端口：`API_PORT`、`FRONTEND_PORT`、`ATTU_PORT` 等（均可用 `.env` 覆盖）

### 2. 🐳 Docker Compose 启动

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f api
```

Compose 会先运行一次性 `migrate` 容器执行 `alembic upgrade head`，成功后启动 `api`，前端 Nginx 反向代理 `/api` 与 `/health`。

常用访问地址：

| 服务 | 地址 |
|---|---|
| 前端页面 | http://localhost:8080 |
| API / Swagger | http://localhost:8000 / http://localhost:8000/docs |
| 健康检查 / 指标 | http://localhost:8000/health / http://localhost:8000/metrics |
| Langfuse | http://localhost:3001 |
| Milvus Attu（Milvus 可视化管理） | http://localhost:3000 |
| Grafana | http://localhost:3002 |
| Prometheus / Alertmanager | http://localhost:9090 / http://localhost:9093 |
| PostgreSQL / Redis | localhost:5432 / localhost:6379 |
| Milvus / SeaweedFS S3 | localhost:19530 / localhost:9000 |

只启动应用最小依赖栈：

```bash
docker compose up -d postgres milvus redis seaweedfs migrate api frontend
```

### 3. 💻 本地开发

后端（Python 3.12）：

```bash
python -m pip install -r requirements.txt
cd backend
python -m alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

前端（Node.js）：

```bash
cd frontend
npm install
npm run dev
```

Vite 默认监听 `5173`，并将 `/api` 代理到 `http://127.0.0.1:8000`。

## 📚 数据初始化与离线构建

首次部署需先初始化存储结构，再构建 PDF 数据。`resource/` 为本地 PDF 资产，未纳入 git。

```bash
# 1. 初始化 PostgreSQL / Milvus / 对象存储
python scripts/init_storage.py

# 2. 构建全部 PDF（默认调用 LLM 抽取指标；加 --skip-llm 仅使用规则指标）
python scripts/build_all.py
python scripts/build_all.py --skip-llm

# 3. 构建单个 PDF
python scripts/build_pdf.py resource/example.pdf

# 4. 初始化 Prompt 版本库与管理员账号
python scripts/seed_prompts.py
python scripts/promote_first_user.py
```

常用维护脚本：

- 🔁 `scripts/rebuild_case_embeddings.py`：补建/重建个例级向量
- 🖼️ `scripts/rebuild_images_all.py`：重建 PDF 图片对象与灾种映射
- 🗺️ `scripts/rebuild_warning_regions.py`：重建预警区域物化表
- 🔄 `scripts/replay_failed_runs.py`：默认 dry-run 重放失败 Agent 运行
- 🔌 `scripts/mcp_smoke.py`：MCP 连接与工具冒烟（需安装 `mcp<2` 且开启 `MCP_ENABLED=1`）
- `scripts/verify_pdf_build.py`：校验 PDF 构建结果完整性
- `scripts/generate_image_review.py` / `scripts/generate_metric_reviews.py`：生成图片与指标抽取结果人工审阅材料
- `scripts/evaluate_answer.py` / `scripts/evaluate_retrieval.py` / `scripts/evaluate_runtime.py`：回答层 / 检索层 / 运行期定向评测
- `scripts/build_phase2_eval_data.py` / `scripts/build_retrieval_golden.py` / `scripts/refresh_golden_chunk_ids.py`：评测数据集构建与维护
- `scripts/seed_eval_trends.py`：导入历史评测趋势数据

## 📊 评测与压测

黄金评测主入口为 `backend/evals/`，命令行兼容 `python -m evals.cli` 与 `scripts/run_evaluation.py`。数据集默认位于 `DEV-DOC/eval_data/golden_v1.json`（含版本清单 `golden_v1_manifest.json`），评测结果写入 `eval_runs` 表，报告默认输出到 `.tmp/eval-report.json` / `.tmp/eval-report.md`。

```bash
# 本地离线评测 + 门禁（跳过需要数据库的引用完整性检查）
python scripts/run_evaluation.py --offline --skip-integrity --gate

# Docker 评测容器内离线评测
docker compose run --profile eval --rm eval python -m evals.cli --offline --skip-integrity --gate

# PowerShell 便捷脚本：离线 / 真实模型 / 导入历史趋势
.\scripts\run_eval_in_docker.ps1 -Offline -Gate
.\scripts\run_eval_in_docker.ps1 -Gate -Tag 20261216
.\scripts\run_eval_in_docker.ps1 -ImportHistory
```

评测辅助命令：

```bash
python scripts/check_evaluation_gate.py --report .tmp/eval-report.json
python scripts/compare_evaluation_baseline.py --report .tmp/eval-report.json
python scripts/record_evaluation_trend.py --report .tmp/eval-report.json
```

常用 CLI 参数：`--dataset` / `--manifest` 指定数据集与清单、`--offline` 离线固定夹具、`--category` / `--case-id` 按分类或单条评测、`--max-concurrency` 并发数、`--output-json` / `--output-md` 输出路径、`--gate` 门禁检查、`--skip-integrity` 跳过引用完整性、`--no-ragas` 关闭 Ragas、`--no-record-db` 不写库、`--import-history` 导入历史趋势、`--trend-archive` 指定趋势归档路径。

真实模型评测默认附带 Ragas 指标（`faithfulness`、`answer_relevancy`），需按需安装 `requirements-eval.txt`，也可用 `--no-ragas` 关闭。评测结果默认写入 `eval_runs`，可用 `--no-record-db` 关闭。

🏋️ 压测（需先启动 `api` 容器）：

```powershell
.\scripts\loadtest\run_loadtest.ps1 -Users 20 -Concurrency 5 -Seconds 60
```

Linux/macOS 使用 `scripts/loadtest/run_loadtest.sh`，Locust 场景位于 `scripts/loadtest/locustfile.py`。

## ✅ 测试与质量检查

```bash
# 编译检查
python -m compileall -q backend/app backend/evals scripts

# Lint（与 CI 一致）
ruff check backend scripts

# 单元测试（无需外部服务）
python -m pytest backend/tests/unit -q

# 集成测试（需要本地 PostgreSQL / Milvus / Redis 等外部服务）
python -m pytest backend/tests/integration -q
```

## 🔄 CI/CD 流水线

GitHub Actions 工作流位于 `.github/workflows/ci.yml`，在 push/PR 时自动执行：

1. **lint**：`ruff check backend scripts`
2. **test**：`pytest backend/tests/unit`
3. **build**：构建 `api` 与 `frontend` 镜像
4. **smoke**：Compose 启动依赖栈后检查 `/health` 与前端页面可达性
5. **evaluation（可选）**：黄金评测门禁 + 基线对比 + 趋势落库，依赖已灌数据的 PG/Milvus 与 DashScope 密钥，默认通过 `workflow_dispatch` 手动触发

## 🔌 主要接口

- 认证：`POST /api/auth/register`、`POST /api/auth/login`、`POST /api/auth/refresh`、`POST /api/auth/logout`、`GET /api/auth/me`
- 问答：`POST /api/query`、`POST /api/query/stream`（SSE）
- 相似个例匹配：`POST /api/smart-case-match/search`、`GET /api/smart-case-match/health`
- 会话与消息：`/api/sessions/*`；消息级操作包含 `feedback`、`report`、`share`、`export-pdf`
- 公开分享与报告：`GET /api/shared-messages/{token}`、`GET /share/{token}`、`GET /api/reports/{filename}`
- 长期记忆：`/api/memories/*`
- 管理后台：`/api/admin/*`、`/api/admin/prompts/*`、`/api/admin/metrics/summary`、`/api/admin/configs/*`
- 系统：`GET /health`、`GET /metrics`

## 📖 文档入口

- 代码结构与精简方案：`DEV-DOC/2026-12-16-代码结构冗余分析与最简整理方案.md`
- 企业级能力设计：`DEV-DOC/2026-12-13-企业级AI应用开发能力补全设计文档.md`
- 长期记忆与画像：`DEV-DOC/2026-12-15-长期记忆画像结构化提取与存储合并设计文档.md`、`DEV-DOC/2026-12-16-长期记忆画像结构化提取与存储合并实现与验证记录.md`
- 评测容器化与落库：`DEV-DOC/2026-12-16-评测流程容器化与评测数据落库设计文档.md`、`DEV-DOC/2026-12-16-评测流程容器化与评测数据落库实现与验证记录.md`
- 连通性审计与后续处理：`DEV-DOC/2026-12-16-连通性审计后续处理设计文档.md`、`DEV-DOC/2026-12-16-连通性审计任务A与B实施与验证记录.md`
- 评测设计与报告：`DEV-DOC/evaluation/` 下的双层评测方案、Ragas 回归报告与 LLM-judge 测评报告；评测容器化与落库见 `DEV-DOC/2026-12-16-评测流程容器化与评测数据落库设计文档.md` 与同名实现与验证记录
- 管理员后台：`DEV-DOC/2026-12-14-管理员后台页面设计文档.md`、`DEV-DOC/2026-12-14-管理员后台后端-指标摘要接口实现与验证记录.md`、`DEV-DOC/2026-12-14-管理员后台前端实现与验证记录.md`
- 企业级阶段实施记录：`DEV-DOC/2026-12-14-阶段1~12`（CI/CD、评测回归、监控告警、RBAC、限流配额、内容安全、Prompt 版本与 A/B、灰度、压测、MCP）、`DEV-DOC/2026-12-15-P0-Ragas客观评测与Grafana面板实现与验证记录.md`
