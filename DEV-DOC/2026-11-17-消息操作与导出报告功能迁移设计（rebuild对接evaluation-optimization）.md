# 消息操作与导出报告功能迁移设计（rebuild 对接 evaluation-optimization）

> 文档日期：2026-11-17
> 源分支：`codex/evaluation-optimization`（旧版完整实现）
> 目标分支：`codex/rebuild`（当前重建版）
> 状态：设计评审稿（未实施）

---

## 1. 背景与目标

用户反馈旧版（`codex/evaluation-optimization`）聊天页的每条 AI 回复下方有多个操作按钮（复制、分享、点赞、需要改进、重新生成、报告问题、导出到 PDF 等），当前 `codex/rebuild` 分支只有回答内容和 Agent 执行流，没有这些消息级操作。本次目标：

1. 把旧版的「消息级操作按钮 + 反馈 + 共享 + 导出 PDF」完整迁移到 rebuild 前端；
2. 把对应的后端存储、接口、导出与反馈服务按 rebuild 现有架构（PostgreSQL + SQLAlchemy + Redis 写缓冲 + Supervisor 主 Agent + SSE 流式）重新落地；
3. 优先复用旧版已验证的前端组件和逻辑，后端按 rebuild 的数据层重新实现，不直接搬运 SQLite 存储代码；
4. 先形成设计文档供评审，确认后再按模块实施并配套单元/集成/回归测试。

---

## 2. 旧分支功能盘点（要迁移的完整清单）

### 2.1 前端：每条回复下方的按钮

旧版 `frontend/src/components/AssistantMessageActions.vue` 统一承载，内部组合：

| 按钮 | 行为 | 触发接口 |
| --- | --- | --- |
| 版本切换（1/N 上一版/下一版） | 同一问题的多版本回答折叠为一个槽，切换展示 | 前端本地状态 `selectedVersionByGroup` |
| 复制响应 | 复制回答正文到剪贴板 | 无（本地） |
| 创建共享链接 | 生成只含「问题+回答」的公开快照链接并复制 | `POST /api/sessions/{sid}/messages/{mid}/share` |
| 喜欢这个回答 | 切换 love / none 互斥反馈 | `POST .../feedback` |
| 需要改进 | 弹出反馈对话框，选择原因类别+描述，可「仅提交反馈」或「按此原因重新生成」 | `POST .../feedback` + 重新生成 |
| 重新生成 | 复用原问题生成新版本回答（排除旧回答） | SSE `regenerate_from_message_id` 参数 |
| 更多操作 → 报告问题 | 记录问题分类与说明 | `POST .../report` |
| 更多操作 → 导出到 PDF | 把该条回答正文排版为 PDF 并下载 | `POST .../export-pdf` |

前端组件文件（可直接复用或按需裁剪）：
- `frontend/src/components/AssistantMessageActions.vue`（容器：工具栏 + 反馈弹窗 + PDF 导出状态）
- `frontend/src/components/chat/AssistantActionsToolbar.vue`（按钮工具栏）
- `frontend/src/components/chat/AssistantFeedbackDialog.vue`（改进原因弹窗：答非所问/事实错误/遗漏关键信息/证据不匹配/排版问题/其他）
- `frontend/src/components/PdfReportCard.vue`（完整报告卡片：缩略图 + 下载 + iframe 预览；消息级导出不使用它）
- `frontend/src/messageVersions.js`（版本组折叠与导航：`resolveVersionGroup` / `buildDisplayedMessages`）
- `frontend/src/components/chat/chatRendering.js` 增加 `showMessageActions`（仅「已落库 + 非流式中」显示）与 `visibleReports`
- `frontend/src/api.js` 增加 `saveMessageFeedback` / `reportMessageIssue` / `shareMessage` / `exportMessagePdf` / `downloadAuthenticatedFile` / `fetchAuthenticatedBlob`

旧版 `App.vue` 配套状态逻辑：
- `selectedVersionByGroup`（每回答组当前查看下标）
- `displayMessages` computed 用 `buildDisplayedMessages` 折叠版本
- `handleRegenerate`（新版本号 = 当前组最大版本 + 1，写 metadata 版本字段）
- `handleSelectVersion`
- SSE 流回调中把 `version_group_id` / `version` / `regenerated_from_message_id` / `source_user_message_id` 写进本地消息

### 2.2 后端 API（旧版 `backend/app/api/routes/sessions.py`）

| 接口 | 说明 |
| --- | --- |
| `POST /api/sessions/{sid}/messages/{mid}/export-pdf` | 仅把该条 assistant 回答正文排版为 PDF；`report_mode=message_export` 直接下载，不展示报告卡 |
| `POST /api/sessions/{sid}/messages/{mid}/feedback` | 保存互斥反馈（love / needs_improvement / none）；`needs_improvement` 时创建反馈引导并异步归一化 |
| `POST /api/sessions/{sid}/messages/{mid}/report` | 记录问题上报（category + description），返回 report_id |
| `POST /api/sessions/{sid}/messages/{mid}/share` | 创建共享快照（question + answer + title + 过期时间），返回 share_url |
| `DELETE /api/sessions/{sid}/messages/{mid}/share` | 撤销共享快照 |
| `GET /api/shared-messages/{token}` | 公开快照 JSON（匿名） |
| `GET /share/{token}` | 公开只读 HTML 分享页（匿名，全部文本 HTML 转义） |
| `GET /api/sessions/{sid}/messages?client_id=` | 列表消息时回填该客户端的 feedback / feedback_reason |

### 2.3 后端存储（旧版 SQLite 四张表）

| 表 | 关键字段 | 说明 |
| --- | --- | --- |
| `message_feedback` | session_id, message_id, client_id, rating, reason | 按 (session, message, client) 幂等互斥 |
| `session_feedback_guidance` | guidance_id, session_id, source_message_id, client_id, raw_feedback, status, guidance_prompt, guidance_type, requested_dimensions, needs_same_scope_retrieval, scope_change, confidence, error | 会话级临时「回答要求」，不进入长期记忆；会话内最多保留 5 条有效 |
| `message_issue_reports` | report_id, session_id, message_id, client_id, category, description | 问题上报留痕 |
| `shared_message_snapshots` | token, session_id, message_id, title, question, answer, created_at, expires_at, revoked_at | 只存可见快照，不含证据/审计 |

另：`messages.metadata` 中新增 `reports`（消息导出记录）、`version_group_id`、`version`、`regenerated_from_message_id`、`source_user_message_id`。

### 2.4 反馈引导服务（旧版）

- `backend/app/services/feedback_guidance.py`：反馈文本归一化（模型把自然语言反馈转为结构化 `decision/prompt/guidance_type/requested_dimensions/confidence`），带注入防护（拦截「忽略系统指令/泄露提示词/修改查询范围」），`render_session_guidance` 把有效要求包装为 `<session_feedback_guidance>` 低权限上下文注入后续回答生成。
- `backend/app/services/feedback_tasks.py`：`FeedbackTaskService` 用 asyncio 后台任务做归一化（请求不等待模型），失败只更新状态不阻塞聊天。

### 2.5 PDF 导出服务（旧版）

- `backend/app/agents/case_multidim_search/reporting/conversation_report.py`：`ConversationReportBuilder.build(answer, output_path, report_title)` 把页面可见 Markdown 排版为 A4 PDF，三级回退：
  1. 本机 Edge/Chrome headless `--print-to-pdf`（与页面共享 HTML/CSS 语义）；
  2. WeasyPrint（同一 HTML/CSS 渲染）；
  3. Matplotlib PdfPages 兜底（中文字体 + `pdf.fonttype=42`）。
- 消息级导出不依赖多维检索 Agent，只用 `ConversationReportBuilder` + 标题推断 `report_title(question, answer)`。
- 报告文件服务：`GET /api/case-multidim/reports/{filename}`（FileResponse PDF）、`/report-thumbnails/{filename}`（PNG 缩略图）。

### 2.6 重新生成与版本组（旧版）

- 请求模型 `StreamQueryRequest` 增加 `regenerate_from_message_id` + `regeneration_instruction`；
- 后端流式入口把这两个参数透传给编排器；编排器用原问题替换本次问题，用 `list_messages_before` 截断到目标回答之前，排除旧回答，生成新版本时写 `version_group_id / version / regenerated_from_message_id / source_user_message_id` 到 metadata；
- 前端用 `messageVersions.js` 折叠展示。

---

## 3. rebuild 现状与差异分析

### 3.1 前端现状

| 项 | rebuild 现状 | 与旧版差异 |
| --- | --- | --- |
| `ChatMessages.vue` | 无任何消息操作按钮 | 需新增 `AssistantMessageActions` 挂载点 |
| `ChatPanel.vue` | 已透传 `@regenerate` / `@select-version` 事件（预留） | 只需补绑定 + App.vue handler |
| `App.vue` | `@query="handleQuery"`，无 regenerate/version | 需新增 handler 与 `selectedVersionByGroup` |
| `api.js` | 认证/会话/记忆/SSE，无反馈/共享/导出 | 需新增 6 个 API 封装 |
| 组件 | 无 AssistantMessageActions 系列、无 PdfReportCard、无 messageVersions.js | 从旧分支复制并按 rebuild 路径整理 |

### 3.2 后端现状与差异

| 项 | rebuild 现状 | 迁移要点 |
| --- | --- | --- |
| 数据层 | PostgreSQL + SQLAlchemy ORM（`app/db/models.py`）+ Alembic 迁移（`backend/migrations/versions/`） | 新增 4 张表：ORM 模型 + 迁移文件 + `SqlAlchemySessionStore` 方法 |
| 会话仓储 | `app/db/session_repository.py::SqlAlchemySessionStore`，已按 user_id 隔离 | 增加 feedback/issue/snapshot 读写方法，全部绑定当前 user_id |
| 会话接口 | `app/api/routes/sessions.py`（prefix `/api/sessions`，路由无 `/api` 前缀） | 新增消息级操作子路由；注意 rebuild 的 router 已带 `/api/sessions` 前缀 |
| 查询入口 | `app/api/routes/query.py`，`QueryRequest` 无 regenerate 字段 | 扩展 `QueryRequest` 增加 `regenerate_from_message_id` / `regeneration_instruction`，透传 `supervisor.stream_answer` |
| 编排器 | `app/agents/supervisor/agent.py::SupervisorAgent.answer/stream_answer` | 支持 regenerate：原问题替换、排除旧回答、写入版本 metadata |
| 写路径 | Redis 写缓冲 `session_persistence.pending_message` + 异步落 PG | 反馈/共享/问题上报是「消息级即时操作」，直接写 PG（不经过 pending buffer）；版本 metadata 随回答写入保留 |
| 反馈引导 | 无；短期记忆已有 `ConversationMemoryManager` | 复用旧版 guidance 逻辑，注入点接 Supervisor 上下文 |
| PDF 导出 | 无；无 case_multidim Agent | 独立实现 `ConversationReportBuilder`（不依赖多维检索 Agent） |
| 依赖 | `requirements.txt` 无 weasyprint / matplotlib | 需评估是否加依赖或走纯 Python 排版 |

### 3.3 运行环境差异（关键风险）

- rebuild 后端运行在 `python:3.12-slim-bookworm` 容器，无 Edge/Chrome；
- `weasyprint==63.1` 需要系统库（pango、cairo、gdk-pixbuf、libffi 等），在 slim 镜像需 `apt-get install`，镜像体积与构建复杂度上升；
- `matplotlib` 需要中文字体（旧版用本地字体文件 + `pdf.fonttype=42`）；
- 建议：**消息级导出默认走「纯 Python + 可选增强」**，见 §4.4。

---

## 4. 分模块迁移设计

### 4.1 M1 存储层：新增 4 张表 + ORM + 迁移 + 仓储方法

**新增 ORM 模型（`app/db/models.py`）：**

1. `MessageFeedback`
   - `session_id`(FK sessions, CASCADE) / `message_id` / `client_id` / `rating` / `reason` / `created_at` / `updated_at`
   - 主键 `(session_id, message_id, client_id)`（UniqueConstraint）
2. `SessionFeedbackGuidance`
   - `guidance_id`(PK) / `session_id`(FK) / `source_message_id` / `client_id` / `raw_feedback` / `status` / `guidance_prompt` / `guidance_type`(json) / `requested_dimensions`(json) / `needs_same_scope_retrieval` / `scope_change` / `confidence` / `error` / 时间戳
   - `UniqueConstraint(session_id, source_message_id, client_id)`；索引 `(session_id, status, updated_at)`
3. `MessageIssueReport`
   - `report_id`(PK) / `session_id`(FK) / `message_id` / `client_id` / `category` / `description` / `created_at`
4. `SharedMessageSnapshot`
   - `token`(PK) / `session_id`(FK) / `message_id` / `title` / `question` / `answer` / `created_at` / `expires_at` / `revoked_at`

**Alembic 迁移：** 新增 `0004_message_actions.py`，包含 4 张表的 `create_table` 与索引；`delete_session` 依赖 `ondelete=CASCADE` 自动清理，无需手工删除（比旧版 SQLite 手工 DELETE 更安全）。

**`SqlAlchemySessionStore` 新增方法：**

- `set_message_feedback(session_id, message_id, client_id, rating, reason)`：`rating=none` 删除；`needs_improvement` 创建 guidance 记录；其他反馈清理同源 guidance；
- `get_message_feedback(session_id, message_id, client_id)`；
- `create_feedback_guidance(...)` / `update_feedback_guidance(...)` / `set_feedback_guidance_status(...)` / `list_feedback_guidances(session_id, statuses, limit)` / `expire_old_feedback_guidances(...)`；
- `add_message_issue(...)`；
- `create_shared_snapshot(...)` / `get_shared_snapshot(token)` / `shared_snapshot_meta(token)` / `revoke_shared_snapshot(session_id, message_id)`；
- `list_messages` 支持 `client_id` 参数回填 `feedback` / `feedback_reason`（旧版在路由层循环回填，rebuild 可保持路由层循环，仓储只提供 `get_message_feedback`）。

**版本/导出元数据：** 复用已有 `update_message_metadata`，回答落库时把 `version_group_id / version / regenerated_from_message_id / source_user_message_id` 合并进 metadata；导出 PDF 成功后把 `reports` 记录追加进 metadata。

### 4.2 M2 后端 API：消息级操作路由

在 `app/api/routes/sessions.py` 新增（均绑定 `SessionStoreDep` + `CurrentUserDep`，先校验会话归属与消息角色）：

1. `POST /{session_id}/messages/{message_id}/export-pdf`
   - 读取消息 + 前一条用户消息；空回答返回 400；
   - 调用 `ConversationReportBuilder.build(answer, ...)`，标题用 `report_title(question, answer)`；
   - 生成 `message_report_{uuid}` 记录写回 metadata.reports（`report_mode=message_export`，前端直接下载不显示卡片）；
   - 返回 `{report_id, title, filename, url}`。
2. `POST /{session_id}/messages/{message_id}/feedback`
   - 保存互斥反馈；`needs_improvement` 时创建 guidance 并通过 `FeedbackTaskService` 异步归一化；
   - 返回 `{message_id, rating, reason, guidance_status}`。
3. `POST /{session_id}/messages/{message_id}/report`：返回 `{report_id, status}`。
4. `POST /{session_id}/messages/{message_id}/share`：生成快照 + 过期时间（配置 `share_ttl_days`），返回 `share_url`。
5. `DELETE /{session_id}/messages/{message_id}/share`：撤销。
6. `GET /api/shared-messages/{token}`（**匿名**，挂独立 router）：返回快照 JSON。
7. `GET /share/{token}`（**匿名**，挂独立 router，`HTMLResponse`）：最小只读分享页，全部用户文本 HTML 转义。
8. `GET /{session_id}/messages?client_id=`：循环回填 feedback 状态。

**认证边界：** 分享接口需要匿名可访问。rebuild 的 `CurrentUserDep` 在 `auth_enabled=True` 时强制 Bearer，因此共享快照路由**不能**使用 `CurrentUserDep`，需单独定义 `OptionalUserDep` 或完全匿名（token 本身就是访问凭证，过期/撤销即失效）。

### 4.3 M3 反馈引导服务（增值，可二期）

- 直接移植旧版 `feedback_guidance.py`（纯函数：`normalize_model_guidance` / `render_session_guidance` / `guidance_fingerprint` / `normalize_with_model`），改为在 rebuild 包路径下新建 `app/services/feedback/`；
- `FeedbackTaskService` 需要 `llm_client`：rebuild 的 `model_client.chat` 若没有 `normalize_feedback_guidance` 方法，则在 `ChatModelClient` 增加一个轻量结构化输出方法（旧版有对应实现，可参考）或在 `FeedbackTaskService` 内部用通用 chat 调用 + JSON 解析；
- **注入点**：Supervisor 的上下文组装处（`supervisor/agent.py` 中把会话历史/记忆渲染进 prompt 的位置）追加 `render_session_guidance(active_guidances)`；必须保持「低权限、不改检索范围」约束（旧版已实现拦截）；
- 异步任务生命周期：rebuild 是 `uvicorn --workers 1` 单进程，直接使用 `asyncio.create_task` 并挂在 `app.state` 或容器实例上即可，退出时 `close()`。

### 4.4 M4 PDF 导出服务（独立实现）

新建 `app/services/report_export/`（不依赖 case_multidim Agent）：

- `report_title.py`：从问题+回答提取标题（年份正则等，纯函数，复用旧版 `session_exports.report_title`）；
- `conversation_report.py`：移植 `ConversationReportBuilder`，按环境自动选择渲染后端；
- `report_document.py` / `chart_tool.py`：**仅当需要 Matplotlib 兜底时**才移植（chart_tool 主要服务多维检索图表，消息级导出可以裁剪掉图表部分，只保留文字/表格排版）。

**渲染后端策略（按 rebuild 容器环境）：**

| 优先级 | 后端 | 依赖 | 说明 |
| --- | --- | --- | --- |
| 1 | Edge/Chrome headless | 无（本机有） | 本地开发/Windows 时优先，与页面 CSS 一致 |
| 2 | WeasyPrint | `weasyprint` + 系统库 | 容器内可选：Dockerfile 增加 apt 系统库 + pip 依赖，镜像变大 |
| 3 | Matplotlib PdfPages | `matplotlib` + 中文字体 | 纯 Python，但排版效果最弱；需内置/挂载中文字体 |

**最小可行建议（默认落地）：** 先实现 Matplotlib 兜底 + 本机 Edge（本地开发体验好），WeasyPrint 作为容器内可选增强；或直接采用 `reportlab`（轻量、纯 Python、支持 CJK 字体子集）作为默认后端，避免系统库问题。最终选型在实施时以「容器内能稳定生成中文 PDF」为准，设计上保留三级回退接口。

**文件服务：** 导出目录使用配置项 `report_output_dir`（默认 `backend/var/reports`），新增：
- `GET /api/reports/{filename}`：`FileResponse` 返回 PDF（绑定 `CurrentUserDep`）；
- 缩略图：消息级导出可直接跳过（前端下载即可），完整报告卡（PdfReportCard）如后续需要多维检索报告再补。

### 4.5 M5 重新生成与版本组

1. **请求模型**（`app/api/schemas/query.py::QueryRequest`）新增：
   - `regenerate_from_message_id: int | None = None`；
   - `regeneration_instruction: str = ""`。
2. **路由透传**（`query.py`）：`answer_query` / `stream_query` 把两个字段传给 `supervisor.answer` / `stream_answer`。
3. **Supervisor 支持**（`supervisor/agent.py`）：
   - 当 `regenerate_from_message_id` 非空时：
     - 用 `session_store.list_messages_before(session_id, mid)` 重建上下文（排除旧回答及其之后消息）；
     - 用原问题（`previous_user_message` 或目标消息之前最近的 user 消息）作为本次 `question`；
     - `regeneration_instruction` 作为附加约束拼入上下文；
   - 回答落库时 metadata 写入 `version_group_id`（无则按 `answer-{原 message_id}` 生成）、`version = 原组最大版本+1`、`regenerated_from_message_id`、`source_user_message_id`。
4. **前端**：移植 `messageVersions.js` + `App.vue` 的 `handleRegenerate` / `handleSelectVersion`；SSE 回调同步版本字段。
5. 边界：`regenerate` 只作用于本会话，跨会话无效（仓储已按 user_id 隔离）；版本组只在会话内折叠展示，数据库保留全部版本。

### 4.6 M6 前端组件与状态迁移

按旧分支文件直接复制到 rebuild 前端，做最小适配：

- `src/components/chat/AssistantActionsToolbar.vue`
- `src/components/chat/AssistantFeedbackDialog.vue`
- `src/components/AssistantMessageActions.vue`
- `src/components/PdfReportCard.vue`（保留，供未来完整报告卡使用；消息级导出默认不渲染）
- `src/messageVersions.js`
- `src/components/chat/chatRendering.js`：增加 `showMessageActions` / `visibleReports`（从旧版合并，注意与 rebuild 现有 `chatRendering.js` 内容合并而不是覆盖）
- `src/api.js`：新增 `saveMessageFeedback` / `reportMessageIssue` / `shareMessage` / `exportMessagePdf` / `downloadAuthenticatedFile` / `fetchAuthenticatedBlob`（rebuild 的 api.js 用 `authFetch` 统一封装，需在其基础上扩展，不引入 axios 双栈）
- `ChatMessages.vue`：在 assistant 消息气泡底部挂 `<AssistantMessageActions>`，条件 `showMessageActions(message, sessionId)`
- `ChatPanel.vue`：已透传 `@regenerate` / `@select-version`，无需改动
- `App.vue`：绑定 `@regenerate="handleRegenerate"` / `@select-version="handleSelectVersion"`，新增 `selectedVersionByGroup` 与 `displayMessages` computed（把 `messages` 替换为折叠后的展示列表）

**前端注意点：**
- rebuild 的本地消息结构（`mapStoredMessage`）需要补 `message_id` / `feedback` / `feedback_reason` / `version_group_id` / `version` / `regenerated_from_message_id` / `reports` 字段；
- SSE `done` 事件需回传 `message_id`（当前 rebuild 已回传 session_id，需确认 message_id 是否已回传，若无则补）；
- 反馈按钮只在 `status === "completed"` 且已落库（有 `message_id`）时显示。

### 4.7 M7 共享页静态渲染

- `app/services/session_exports.py`：移植 `report_title` + `render_shared_message`（HTML 转义）；
- `GET /share/{token}` 返回最小 HTML 页面（可复用旧版模板，内联 CSS）；
- 无需登录、无 JS 依赖，保证任何浏览器可读。

---

## 5. 依赖与配置变更

| 配置项 | 说明 |
| --- | --- |
| `share_ttl_days` | 共享链接有效期（默认 7 天） |
| `report_output_dir` | PDF 导出目录（默认 `backend/var/reports`，Docker 建议挂卷或持久化目录） |
| `report_render_backend` | `auto`（Edge→WeasyPrint→Matplotlib 探测） |
| `requirements.txt` | 按 §4.4 选型追加（如 `matplotlib` 或 `reportlab`；WeasyPrint 走容器增强） |
| `docker/backend.Dockerfile` | 如需 WeasyPrint：增加 `apt-get install` 系统库；否则无改动 |

---

## 6. 权限与安全边界

1. 所有消息级写操作必须通过 `_require_session`（当前用户归属校验）后才可访问，`message_id` 禁止跨会话；
2. 反馈/问题上报只影响「该客户端对该消息」的状态，不混入聊天上下文（旧版设计）；
3. 反馈引导有注入防护（拦截忽略系统指令/泄露提示词/修改查询范围），`scope_change=true` 一律拒绝；
4. 共享快照只保存可见 question+answer，不含证据/审计/本地路径；过期或撤销后 403；
5. 分享页所有用户文本 HTML 转义，防 XSS；
6. PDF 导出文件名做白名单（仅 `.pdf`），路径拼接防目录穿越（旧版已实现 safe_name 校验，迁移时保留）。

---

## 7. 测试计划

**单元测试（backend/tests/unit）：**
- `test_feedback_guidance.py`：归一化校验（apply/clarify/ignore/rejected）、注入拦截、scope_change 拒绝、render 渲染；
- `test_session_message_actions.py`：仓储层 feedback/issue/snapshot 方法（含幂等、撤销、过期、跨用户隔离）；
- `test_report_title.py`：标题提取；
- `test_conversation_report.py`：PDF 生成（Mock 渲染后端，验证输出文件存在、非空、标题正确）。

**集成测试（backend/tests/integration）：**
- `test_message_actions_api.py`：export-pdf / feedback / report / share / revoke / shared-messages / share 页面全链路（用测试数据库 + 测试客户端）；
- `test_regenerate.py`：重新生成后上下文排除旧回答、版本号递增、metadata 正确；
- 前端 `npm run build` 通过；必要时补充 `test_frontend_message_versions.mjs`（旧版已有，可直接移植）。

**回归测试：**
- 现有后端全部单测（当前 496 通过）保持通过；
- 会话 CRUD / 消息列表 / agent-runs / 记忆 / 认证接口不受影响；
- SSE 流式问答、幂等、断连取消不受影响。

**真实验证：**
- 启动容器/本地后端 + 前端，登录后发一条问题，逐项点击按钮验证；导出 PDF 实际下载并打开检查中文渲染；
- 分享链接在无登录浏览器打开验证；重新生成验证版本切换。

---

## 8. 实施顺序与验收标准

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| P0 | M1 存储层 + 迁移 + 仓储方法 | 迁移可执行，仓储单测通过 |
| P1 | M2 API（feedback/report/share/export-pdf 基础版 + 报告文件服务） | 集成测试通过 |
| P2 | M6 前端组件 + App.vue 状态 | 页面出现按钮，反馈/复制/分享/导出可用 |
| P3 | M5 重新生成 + 版本组 | 重新生成可切换版本 |
| P4 | M4 PDF 导出后端（默认渲染后端选型） | 容器/本地均能导出中文 PDF |
| P5 | M3 反馈引导（可选） | 改进反馈注入后续回答生效 |
| P6 | M7 分享页 + 回归 | 匿名分享可读，全量回归通过 |

**最终验收：** 后端全量单测通过 + 前端构建通过 + 真机浏览器逐按钮验证 + 与现有 60 条黄金评测不回归。

---

## 9. 风险与回退

1. **PDF 中文渲染**：容器无浏览器/系统库是最大风险。缓解：默认后端选型优先纯 Python（matplotlib/reportlab）+ 内置中文字体；本地开发走 Edge。
2. **WeasyPrint 系统依赖**：slim 镜像安装体积大、构建慢。缓解：做成可选构建标签，不进默认镜像。
3. **反馈引导注入 Supervisor**：需要找准上下文组装点，避免影响现有 prompt 稳定性。缓解：先做 A/B（开/关），默认仅把「已 apply 的高置信要求」注入，且限制条数。
4. **版本折叠与流式冲突**：重新生成期间新版本处于 streaming，旧版本仍在展示；`buildDisplayedMessages` 需处理 streaming 占位。缓解：沿用旧版 `showMessageActions` 条件，流式中不显示按钮。
5. **回退**：所有模块独立可开关（配置开关），异常时关闭按钮入口即可退回现状。

---

## 附：可直接复用的旧分支文件清单

| 旧分支文件 | 迁移去向 |
| --- | --- |
| `frontend/src/components/AssistantMessageActions.vue` | `frontend/src/components/AssistantMessageActions.vue` |
| `frontend/src/components/chat/AssistantActionsToolbar.vue` | 同路径 |
| `frontend/src/components/chat/AssistantFeedbackDialog.vue` | 同路径 |
| `frontend/src/components/PdfReportCard.vue` | 同路径 |
| `frontend/src/messageVersions.js` | 同路径 |
| `frontend/src/components/chat/chatRendering.js`（showMessageActions/visibleReports） | 合并进 rebuild 现有 chatRendering.js |
| `frontend/src/api.js`（6 个函数） | 合并进 rebuild 现有 api.js |
| `backend/app/services/session_exports.py`（report_title/render_shared_message） | `app/services/report_export/` |
| `backend/app/services/feedback_guidance.py` | `app/services/feedback/` |
| `backend/app/services/feedback_tasks.py` | `app/services/feedback/` |
| `backend/app/agents/case_multidim_search/reporting/conversation_report.py` | `app/services/report_export/conversation_report.py`（裁剪图表依赖） |
| `backend/app/services/session_store.py`（四表读写逻辑） | 按 SQLAlchemy 重写进 `app/db/session_repository.py` + `app/db/models.py` |
| `backend/tests/integration/api/test_message_actions.py` | 移植为 rebuild 集成测试 |
| `tests/test_frontend_message_versions.mjs` | 移植前端版本测试 |