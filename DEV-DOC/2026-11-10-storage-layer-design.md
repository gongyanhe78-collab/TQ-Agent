# 2026-11-10 存储层设计（PostgreSQL + Milvus + 对象存储落地）

> 分支：`codex/rebuild`　功能参照基准：`codex/evaluation-optimization`（最新版）
> 前置文档：`DEV-DOC/2026-11-10-data-architecture-design.md`（数据架构与三存储方案，本文档引用其第 7 章）
> 本文档回答三个问题：① 存储层是怎么回事、要怎么做；② 需要真实抽取信息入库吗；③ 需要 Docker Desktop 吗

---

## 1. 存储层是怎么回事

### 1.1 分层定位

后端按 领域层(domain) → 存储层(storage) → 构建器(builder) → 检索/Agent(agents) → API(api) 分层：

| 层 | 现状 | 职责 |
|---|---|---|
| domain（领域层） | ✅ 已完成 | 词表/数据模型/文本解析/指标抽取（`taxonomy.py`、`models.py`、`parsing.py`、`metrics_parser.py`、`llm_extractor.py`、`disaster_profile.py`） |
| storage（存储层） | 本轮设计、下一轮实现 | 三存储的连接、Schema/集合/桶管理、读写仓库 |
| builder（构建器） | 未实现 | 构建期数据流：把 domain 解析结果**预计算**写入三存储 |
| agents / api（运行期） | 未实现 | 运行期**只读**存储，不再抽取 |

存储层不是“数据库连接工具类”，而是**三存储的落地管理层**：负责连接配置、Schema 迁移、集合/桶初始化、幂等重建、一致性写入与仓库接口。

### 1.2 三存储职责（复用设计文档 7.1）

| 存储 | 职责 | 存什么 |
|---|---|---|
| PostgreSQL | 结构化事实库（**唯一权威**） | 个例、灾种/区域/指标、预警、文本分块、图件元数据、快照记录、构建任务状态、人工复核清单 |
| Milvus | 向量检索 | 个例级向量 `case_embedding`、文本块级向量 `chunk_embedding` |
| 对象存储（S3 兼容：SeaweedFS/MinIO/云 OSS） | 对象存储 | 图件 `case-images`、快照/导出 `case-snapshots`、构建中间产物 `build-artifacts` |
| Redis（可选） | 缓存/会话 | 问答会话、检索缓存 |

### 1.3 要怎么做（落地清单）

1. 补 `.env` 存储配置（见第 4 章）；
2. `compose.yaml` 定义 postgres / milvus / seaweedfs 服务（见第 5 章）；
3. `backend/app/core/config.py` 扩展 `Settings`（沿用旧分支 `codex/evaluation-optimization` 的 config 模式），新增 PG / MINIO 连接配置；
4. `backend/migrations` 用 Alembic 管理 PG Schema（当前目录为空，需初始化）；
5. `storage/postgres`：连接池 + 仓库（case / metric / region / warning / chunk / image / build_task / review）；
6. `storage/milvus`：collection 管理（ensure / upsert / delete_by_case / search）；
7. `storage/minio`（S3 兼容客户端，minio SDK，可指向 SeaweedFS/MinIO/云 OSS）：bucket 管理（ensure / put / presigned_url / delete_prefix）；
8. `builder`：PDF → domain 解析 → **先 PG、次 Milvus、再对象存储**、元数据回写（见第 10 章）；
9. 幂等重建：按 `case_code` 先清后写（见第 9 章）。

---

## 2. 需要真实抽取信息入库吗

**回答：需要，但采用“构建时预计算结构化入库”，不是运行时实时抽取。**

- **构建时（builder）**：对 `resource/` 7 份 PDF，用领域层的“规则 + LLM 混合抽取”（5 过程黄金标注召回率已到 92.2%）把指标、灾种、区域、预警等抽成结构化数据，写入 PG；同时切分文本块向量化进 Milvus；提取图件进对象存储（SeaweedFS）；
- **运行时（agents/api）不抽取**：问答阶段只从 PG / Milvus / 对象存储检索，保证响应稳定、可解释、可回归——这正是“指标构建时预计算入库”的决策原因；
- **入库的是“真实抽取信息”吗**：是。所有入库指标都带 `source_text` 原文溯源字段（黄金标注集验证时已确立），可追溯到 PDF 原文；语义边界项（剩余 4 条漏项 + 全量构建中置信度不足项）走人工复核清单确认后入库，保证权威性；
- **为什么不能在运行时再抽**：LLM 抽取一次需数秒到数十秒，会显著拖慢问答链路；且每次抽取结果不稳定，无法做 QA 回归。

---

## 3. 需要 Docker Desktop 吗

**回答：本地开发 / 构建阶段需要（推荐）；生产环境可以不用。**

| 方式 | 适用 | 优点 | 缺点 |
|---|---|---|---|
| 本地 Docker Desktop + Compose | 开发、构建入库、评测 | 一键起 PG/Milvus/SeaweedFS，版本可控，配置即代码 | 占内存（Milvus 建议 ≥8G）、首次拉镜像慢 |
| 云服务 / 远程实例 | 生产 | 免运维、高可用、无需本地 Docker | 成本、网络、密钥管理 |

**建议**：开发与构建阶段用 Docker Desktop + `compose.yaml`（postgres / milvus / seaweedfs 三个服务），通过 `.env` 切换连接地址；生产部署时把 `DATABASE_URL` / `MILVUS_URI` / `MINIO_ENDPOINT` 指向云服务即可，**代码无需改动**。

注意事项：
- Milvus 本地建议 standalone 模式（内嵌 etcd），内存 8G 以上；
- Windows 上 Docker Desktop 需要开启 WSL2 后端；
- 数据持久化用 named volume，避免容器重建丢数据。

---

## 4. 存储配置清单（.env 补齐方案）

当前 `.env` 已有：`DASHSCOPE_*`、`VECTOR_BACKEND=milvus`、`MILVUS_URI=http://milvus:19530`、`WEB_SEARCH_*`、`MODEL_*`。
**缺失需补齐**（追加到 `.env`）：

```ini
# PostgreSQL
POSTGRES_USER=risk
POSTGRES_PASSWORD=risk_password
POSTGRES_DB=risk
POSTGRES_HOST=localhost          # compose 网络内用 postgres
POSTGRES_PORT=5432
DATABASE_URL=postgresql+psycopg://risk:risk_password@localhost:5432/risk

# 对象存储（S3 兼容：本地 SeaweedFS，生产 MinIO / 云 OSS）
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=risk_minio
MINIO_SECRET_KEY=risk_minio_secret
MINIO_SECURE=false               # 本地 http
MINIO_BUCKET_IMAGES=case-images
MINIO_BUCKET_SNAPSHOTS=case-snapshots
MINIO_BUCKET_ARTIFACTS=build-artifacts

# Milvus（已有，供参考；本机开发用 localhost）
VECTOR_BACKEND=milvus
MILVUS_URI=http://localhost:19530
# 混合检索（稠密 + 稀疏，RRF 融合）参数
MILVUS_DENSE_TOP_K=30
MILVUS_SPARSE_TOP_K=30
MILVUS_RRF_K=60
```

注意：
- `MILVUS_URI` 在 compose 网络内是 `http://milvus:19530`，本机开发是 `http://localhost:19530`；统一在 `core/config.py` 读取，避免硬编码；
- `MILVUS_DENSE_TOP_K / MILVUS_SPARSE_TOP_K / MILVUS_RRF_K` 为 HybridSearch 融合参数（沿用旧分支 `codex/evaluation-optimization` 的既有命名）；
- 每个服务镜像只保留**一个版本**：拉取失败或版本不兼容时删除不兼容镜像，避免多版本并存；
- `.env` 中 `DASHSCOPE_API_KEY` 出现重复，建议清理为单份。

## 5. Docker Compose 服务定义

**方案：根目录一份 `compose.yaml`，`name: risk-master-rebuild`，`docker compose up -d` 一键启动全部服务。**

要点：
- 项目名固定为 `risk-master-rebuild`，网络固定为 `risk-stack`，volume 全部加 `risk-` 前缀，避免与别的项目的容器/卷混淆；
- 每个服务镜像**固定一个版本**（优先用本地已有镜像），拉取失败或版本不兼容时删除不兼容镜像；
- Milvus 固定 **v2.5.18**（支持 BM25 Function + HybridSearch），不使用 3.x；
- 默认全部启动（postgres / milvus / seaweedfs / redis / attu），后端 api 服务待有 Dockerfile 后再加入。

```yaml
name: risk-master-rebuild

services:
  postgres:
    image: public.ecr.aws/docker/library/postgres:16.4-alpine3.20
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-risk}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-risk_password}
      POSTGRES_DB: ${POSTGRES_DB:-risk}
      PGDATA: /var/lib/postgresql/data/pgdata
      TZ: ${TZ:-Asia/Shanghai}
    ports:
      - "${POSTGRES_PORT:-5432}:5432"
    volumes:
      - risk-postgres-data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER} -d ${POSTGRES_DB} -h 127.0.0.1"]
      interval: 10s
      timeout: 5s
      retries: 10
      start_period: 20s
    restart: unless-stopped

  milvus:
    image: milvusdb/milvus:v2.5.18
    command: ["milvus", "run", "standalone"]
    environment:
      TZ: ${TZ:-Asia/Shanghai}
      ETCD_USE_EMBED: "true"
      ETCD_DATA_DIR: /var/lib/milvus/etcd
      COMMON_STORAGETYPE: local
      LOCAL_STORAGE_PATH: /var/lib/milvus/storage
    ports:
      - "${MILVUS_PORT:-19530}:19530"
      - "9091:9091"
    volumes:
      - risk-milvus-data:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "--fail", "--silent", "http://127.0.0.1:9091/healthz"]
      interval: 10s
      timeout: 5s
      retries: 20
      start_period: 60s
    restart: unless-stopped

  seaweedfs:
    image: chrislusf/seaweedfs:latest
    command: ["server", "-s3", "-dir=/data", "-s3.port=9000"]
    environment:
      TZ: ${TZ:-Asia/Shanghai}
    ports:
      - "${MINIO_PORT:-9000}:9000"   # S3 API（对外端口沿用 MINIO_PORT 语义）
      - "9333:9333"                   # master（健康检查/管理）
    volumes:
      - risk-seaweedfs-data:/data
    restart: unless-stopped
    networks:
      - risk-stack

  redis:
    image: public.ecr.aws/docker/library/redis:7.2.5-alpine
    command: ["redis-server", "--appendonly", "yes", "--maxmemory", "256mb", "--maxmemory-policy", "allkeys-lru"]
    ports:
      - "${REDIS_PORT:-6379}:6379"
    volumes:
      - risk-redis-data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 3s
      retries: 10
    restart: unless-stopped

  attu:
    image: zilliz/attu:v2.5.10
    environment:
      MILVUS_URL: http://milvus:19530
    ports:
      - "${ATTU_PORT:-3000}:3000"
    depends_on:
      milvus:
        condition: service_healthy
    restart: unless-stopped

volumes:
  risk-postgres-data:
  risk-milvus-data:
  risk-seaweedfs-data:
  risk-redis-data:
```

补充说明：
- 用 `${VAR:-default}` 引用 `.env`，未配置时走默认值，Compose 自动加载；
- 本机开发连接地址（`core/config.py` 读取）：`localhost:5432`、`http://localhost:19530`、`localhost:9000`；
- Milvus standalone 内存建议 ≥8G（Docker Desktop 资源设置）；
- attu 是 Milvus 可视化管理 UI（浏览器访问 `http://localhost:3000`），可选但默认启动；
- 后端 api / builder 服务待重建分支有 Dockerfile 后再追加到 compose。

## 6. PostgreSQL 落地

### 6.1 Schema 来源

复用设计文档 7.2 的表：`case_record`、`disaster_type`、`disaster_family`、`case_disaster`、`region`、`region_alias`、`case_region`、`metric_definition`、`case_metric_value`、`text_chunk`、`warning`、`case_warning`、`image_metadata`、`image_disaster`（图片-灾种多对多映射，新增）、`snapshot`、`build_task`。其中 `text_chunk` 新增 `title` 字段（层级标题：过程标题 -> 小节标题）。
> 设计文档 7.2 的 SQL 块为基线；`metric_definition` / `case_metric_value` / `warning` / `case_warning` 的完整定义见设计文档第 5、6 章，实现时一并补全。

### 6.2 迁移策略（Alembic）

- `backend/migrations` 当前只有 `.gitkeep`，需要 `alembic init backend/migrations` 初始化；
- 迁移文件按阶段拆分：`0001_base`（核心表 + 枚举字典种子数据）、`0002_review`（人工复核清单）……
- 应用：`alembic upgrade head`；回滚：`alembic downgrade -1`；
- 种子数据（`disaster_type` / `region` / `metric_definition`）由 `domain/taxonomy.py` 提供，作为迁移数据写入。

### 6.3 人工复核清单落库（新增 `metric_review` 表）

针对“语义边界”指标（当前 4 条漏项 + 未来全量构建中置信度不足项）：

```sql
CREATE TABLE metric_review (
    review_id     UUID PRIMARY KEY,
    case_id       UUID REFERENCES case_record(case_id),
    metric_code   VARCHAR(32) NOT NULL,
    extracted     JSONB NOT NULL,       -- 抽取的原始结果
    golden_hint   JSONB,                -- 黄金/人工期望（可选）
    status        VARCHAR(16) NOT NULL DEFAULT 'pending',  -- pending/confirmed/rejected
    reviewed_by   VARCHAR(64),
    reviewed_at   TIMESTAMPTZ,
    comment       TEXT
);
```

builder 输出 review 清单，人工确认后回写 status；被 rejected 的指标不进入 `case_metric_value`。

### 6.4 仓库层结构（`backend/app/storage/postgres/`）

```text
backend/app/storage/postgres/
  __init__.py
  connection.py    # 连接池（psycopg / SQLAlchemy），读取 core.config
  repositories/    # case_repo / metric_repo / region_repo / warning_repo
                   # chunk_repo / image_repo / build_repo / review_repo
```

按 AGENTS.md 约定：每个文件 ≤250 行、职责单一、类与参数写注释。

---

## 7. Milvus 落地

### 7.1 版本与连接

- 固定镜像 **milvusdb/milvus:v2.5.18**（支持 BM25 Function、SPARSE_FLOAT_VECTOR、HybridSearch），不使用 3.x；
- 连接：`pymilvus`，`MILVUS_URI`（compose 网络内 `http://milvus:19530`，本机 `http://localhost:19530`）。

### 7.2 两个 collection（混合索引）

- `case_embedding`（个例级画像，**仅稠密**）：`id`(int64, auto_id)、`case_id`(varchar, 主键)、`embedding`(float_vector)；索引 HNSW、度量 COSINE；
- `chunk_embedding`（文本块级 RAG，**稠密 + 稀疏混合**）：
  - 字段：`id`(int64, auto_id)、`chunk_id`(varchar, 主键，引用 PG `text_chunk`)、`case_id`(varchar)、`chunk_type`(varchar)、`title`(varchar，层级标题：过程标题 -> 小节标题，个例定位)、`text`(varchar, `enable_analyzer=True`, analyzer=`{"type":"chinese"}`)、`dense_vector`(float_vector)、`sparse_vector`(sparse_float_vector)、`seq`(int64)；
  - 稀疏向量由 **BM25 Function**（`text_bm25`：`text` → `sparse_vector`）自动生成；
  - 索引：`dense_vector` → HNSW/COSINE；`sparse_vector` → `SPARSE_INVERTED_INDEX`/BM25（`bm25_k1=1.2, bm25_b=0.75`）；
  - 检索：HybridSearch（dense top_k + sparse top_k）+ **RRF 融合**（`rrf_k`，默认 60），参数来自 `.env` 的 `MILVUS_DENSE_TOP_K / MILVUS_SPARSE_TOP_K / MILVUS_RRF_K`。

### 7.3 切分策略（按个例切分，领域层生成）

- **边界**：所有块以 `ParsedCase` 为边界，不跨个例合并文本；每个块挂 `case_id` + `case_code`；
- **块标题（title）**：每个 chunk 带层级标题 `title` = `过程标题 -> 小节标题`（如 `7月28日高温灾害 -> 实况描述`），无小节时仅过程标题；title 同时承担**个例定位**作用；
- **月度总结例外**：PDF 开头的"天气气候概况/月内天气概况"不属于任何个例；当前由 `split_processes()` 过滤，不进入 `ParsedCase.chunks`，后续如需检索由 builder 单独生成 `monthly_summary` 类型块（无 `case_id`）；
- **类型（chunk_type）**：`summary / weather_facts / circulation / forecast / warning` 5 类；
- **粒度**：目标块长 **400~600 字**，先按段落切，段落超长按句子切，过短与相邻段合并；同类型相邻块重叠 **1 句**；
- **序号**：同类型内 `seq` 从 1 递增，PG 唯一键 `(case_id, chunk_type, seq)`；
- **图片对应**：图片按所在小节归属到文本块（`image_metadata.chunk_id`），图注文本存 `caption` 且与图片一一对应；图片-灾种映射存 PG `image_disaster`；
- **生成函数**：领域层 `chunking.py::build_text_chunks()` 已实现，`parsing.py::parse_pdf_text()` 自动填充 `ParsedCase.chunks`；每块带 `title`、`case_id`、`case_code`；
- **个例级向量**：`case_embedding` 由 `summary` + `weather_facts` 聚合生成。

### 7.4 实现（`backend/app/storage/milvus/`）

```text
backend/app/storage/milvus/
  __init__.py
  client.py        # pymilvus 连接（MILVUS_URI）
  collections.py   # ensure_collection / drop / upsert / delete_by_case_id / hybrid_search
```

要点：
- 向量维度由嵌入模型决定：`DASHSCOPE_EMBEDDING_MODEL=text-embedding-v4`（需先跑一次实测输出维度，再定 collection schema）；
- 重建时按 `case_id` 过滤删除，保证与 PG 一致；
- 查询先 PG 白名单（灾种/区域/时间/指标过滤）再进 Milvus，减少无效语义召回；
- 稀疏检索用 BM25 Function 生成的 `sparse_vector`，无需额外训练。

## 8. 对象存储落地（S3 兼容：SeaweedFS / MinIO / 云 OSS）

### 8.1 三个 bucket（复用设计文档 7.4）

- `case-images`：`{case_code}/{image_type}/{page}_{seq}.png`（长期保留）；例：`2025-07-03/radar/p12_01.png`；
- `case-snapshots`：`{case_code}/{snapshot_type}/{yyyymmdd_hhmmss}.pdf`；
- `build-artifacts`：构建中间产物（可选，不入库）。

图件类型枚举（沿用旧系统 8 类）：radar / satellite / precipitation / wind / sounding / synoptic / temperature / warning。

图注与图片对应：提取图片时同步提取图注文本存入 `image_metadata.caption`，并按所在小节关联 `chunk_id`；图片与灾种的对应关系存 PG `image_disaster` 表。

### 8.2 实现（`backend/app/storage/minio/`，S3 兼容客户端）

```text
backend/app/storage/minio/
  __init__.py
  client.py     # minio SDK 连接任意 S3 兼容端点（默认 SeaweedFS，生产 MinIO/云 OSS）
  buckets.py    # ensure_bucket / put_object / presigned_url / delete_prefix
```

要点：
- 图件从 PDF 按页 / 内嵌图片提取（Poppler / pdfplumber），对象键内嵌 `case_code` 便于反推；
- 对外访问用预签名 URL（`presigned_url`），不开放公开桶。
- 本地 Filer Web UI：`http://localhost:8888`（compose 已映射 `8888:8888`），可浏览 `/buckets/case-images`、`/buckets/case-snapshots`、`/buckets/build-artifacts`；`http://localhost:9333` 仅用于 Master/Volume 状态。

---

## 9. 三存储关联与一致性（复用设计文档 7.5）

- 统一以 **`case_id` 为全局主键**，二级关联 `chunk_id` / `image_id` / `snapshot_id`；
- 写入顺序：**先 PG**（拿到 `case_id`/`chunk_id`）→ **Milvus** → **对象存储** → 元数据回写 PG；
- 任一步失败：`build_task.status=failed`，可整体重跑该 PDF；
- 幂等重建：同一 `case_code` 重建时，先 PG 级联删除 + Milvus 按 `case_id` 删 + 对象存储按前缀删，再全量写入；
- `build_task` 状态机：`pending → parsing → pg_done → vector_done → minio_done → done / failed`。

---

## 10. 构建期入库流程（builder）

```text
resource/*.pdf
 1. 文本抽取（pypdf / pdfplumber）
 2. 过程切分 → ParsedCase（domain/parsing.py，共 24 个过程）
 3. 结构化解析（规则 + LLM 混合，召回 92.2%）
    ├─ 灾种 → case_disaster；区域 → case_region；指标 → case_metric_value
    ├─ 预警 → warning / case_warning；摘要/实况/环流 → case_record
    └─ 语义边界项 → metric_review（pending）
 4. 写 PG（先，事务内）
 5. 领域层按个例切分生成 TextChunk → 稠密向量（text-embedding-v4）+ BM25 稀疏向量 → 写 Milvus 混合索引（次）
 6. 提取图件 → 上传对象存储（SeaweedFS，再次）
 7. image_metadata 回写 PG
 8. 可选快照 → 对象存储 case-snapshots + snapshot 表
 9. build_task 置 done；人工复核 metric_review → confirmed 后正式生效
```

**小步实施顺序（建议）**：
1. `docker compose up -d`（一键启动 postgres / milvus / seaweedfs / redis / attu），健康检查通过；
2. `python scripts/init_storage.py`，完成 PG 迁移、种子数据、Milvus collection 与对象存储 bucket；
3. 检查初始化结果中的 18 张表、2 个 collection、3 个 bucket；
4. builder 先只跑 **1 个 PDF**（如 1 月），检查 PG 数据 + review 清单；
5. 全量 7 份 PDF，24 个过程入库。

---

## 11. 与运行期的关系

运行时（agents / api）**只读**存储：
- 意图解析（query_intent）出结构化条件 → PG 过滤出 `case_id` 白名单 → Milvus 语义召回 + 白名单过滤 → 融合排序 → 答案组装（引用 PG 指标值、对象存储图件预签名 URL、PG 预警）；
- 运行时不再调用抽取，保证速度与稳定。

---

## 12. 实施阶段（本轮之后）

| 阶段 | 内容 | 产出 |
|---|---|---|
| 1 | 补 `.env` + `compose.yaml` + 起三存储 | 环境就绪 |
| 2 | `core/config.py` 扩展 + Alembic 初始化 + `0001_base` 迁移 | PG Schema 就绪 |
| 3 | `storage/milvus` + `storage/minio`（S3 兼容）初始化 | 集合/桶就绪 |
| 4 | `storage/postgres` 仓库 + builder 小步（1 个 PDF） | 首个过程入库 |
| 5 | 全量构建 + 人工复核清单 | 24 个过程入库 |

---

## 13. 风险与待确认

- Milvus standalone 内存需求（≥8G），需在 Docker Desktop 资源设置里确认；
- `text-embedding-v4` 输出维度需实测后定 collection schema；
- 图件提取方式（PDF 内嵌图片 vs 页面截图）影响图件对象质量，需先试点；
- 旧分支 compose 的 `DATABASE_URL` 使用 `postgresql+psycopg://risk:...@postgres:5432/risk`，本重建沿用该命名与凭据；
- `.env` 中 `DASHSCOPE_API_KEY` 重复，建议清理；
- 生产切云服务时，密钥走环境变量 / 密钥管理，不入库。

---

## 14. 当前实现状态（2026-11-10）

已完成存储层初始化，并用 1 月 PDF 完成业务小步验证：

| 项目 | 当前状态 |
|---|---|
| PostgreSQL | Alembic `0001_core_schema` + `0002_images_build_review` 已执行，共 18 张表（含 `alembic_version`） |
| PostgreSQL 种子 | 17 个标准灾种、56 条灾种家族关系、22 个区域、34 个区域别名、39 个指标定义 |
| Milvus | `case_embedding`（稠密）、`chunk_embedding`（稠密 + 稀疏 BM25）已创建 |
| 对象存储 | `case-images`、`case-snapshots`、`build-artifacts` 三个 bucket 已创建 |
| 业务数据 | 1 月 PDF 已入库：3 个过程、26 个文本块、26 个向量、49 条指标；其余 6 份 PDF 与图片尚未构建 |

初始化入口：

```powershell
python -m pip install -r requirements.txt
docker compose up -d
python scripts/init_storage.py
```

说明：
- 宿主机运行 Python 时 `.env` 的 `MILVUS_URI` 使用 `http://localhost:19530`；未来后端容器内运行时改为 `http://milvus:19530`。
- `chunk_embedding` 的稠密维度由 `MILVUS_DENSE_DIM` 控制，当前默认 1024，必须与 `text-embedding-v4` 实际输出一致。
- 初始化是幂等的：重复执行不会重复创建表、collection 或 bucket，也不会重复插入字典数据。

---

## 15. Builder 小步验证（2026-11-10，1 月 PDF）

已实现单 PDF Builder：

```text
PDF 读取
 → 领域层过程切分/灾种/区域/文本块
 → 规则 + LLM 指标抽取
 → PostgreSQL（case_record/case_disaster/case_region/case_metric_value/text_chunk）
 → text-embedding-v4（1024 维）
 → Milvus chunk_embedding（稠密 + BM25 稀疏）
```

1 月 PDF 实际结果：

| 项目 | 结果 |
|---|---:|
| 个例 | 3 |
| 文本块 | 26（weather_facts 5 / circulation 13 / forecast 7 / summary 1） |
| Milvus 向量 | 26 |
| 指标 | 49（7 / 14 / 28） |
| 模式评分/可降水量/降温误入大风噪声 | 0 |

复现命令：

```powershell
python scripts/build_pdf.py "resource/山西省2025年1月天气过程总结.pdf"
python scripts/verify_pdf_build.py "resource/山西省2025年1月天气过程总结.pdf"
```

详细核对结果见 `DEV-DOC/2026-11-10-builder-january-pdf-verification.md`。

当前状态（2026-11-11）：
- 7 份 PDF 已全部构建完成；
- 24 个过程、166 个文本块、166 个 chunk 向量、24 个 case 向量、387 条指标、204 张图片、197 条图片-灾种映射已入库；
- 图片切分、图注绑定、SeaweedFS 上传、`image_disaster` 回写、`case_embedding` 和 `metric_review` 自动生成均已实现；
- 仍待完成：44 条指标复核、94 张图片类型人工抽检、运行期检索与问答 Agent 接入。

全量核对结果见 `DEV-DOC/2026-11-11-full-build-verification.md`。
