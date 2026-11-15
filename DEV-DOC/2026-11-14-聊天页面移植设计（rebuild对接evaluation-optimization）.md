# 2026-11-14 聊天页面移植设计（rebuild 对接 evaluation-optimization）

> 状态：已实施并验证（2026-11-14 完成页面移植与适配，普通问答与相似个例问答均通过页面实测）
> 关联分支：codex/rebuild（目标）、codex/evaluation-optimization（参考基准）
> 范围：先不做 JWT 认证与会话管理，先把对话页面跑起来

---

## 一、背景与目标

- `codex/rebuild` 分支的后端已经完整（Supervisor 主 Agent + 子 Agent + SSE `/api/query/stream` + 相似个例 `/api/smart-case-match/search`），但 **前端源码缺失**：`frontend/` 下只有 `dist/`、`node_modules/` 构建产物，没有 `src/`。
- `codex/evaluation-optimization` 分支有一整套可用的 Vue3 + Vite + Element Plus 前端，包含完整的对话页面，但它同时绑定了 **JWT 登录、会话列表/消息版本、PDF 报告导出、相似个例资产加载** 等能力。
- 目标：**参考 evaluation-optimization 的对话页面，把最小可用的聊天界面移植到 rebuild**，一期只做“输入问题 → SSE 流式回答 → markdown/图片/相似个例卡片渲染”，不接登录与会话持久化。

## 二、现状盘点

### 2.1 evaluation-optimization 前端（参考源）

| 文件 | 作用 | 是否保留 |
| --- | --- | --- |
| `src/App.vue` | 整体布局：登录页 / 会话列表 / ChatPanel / 用户菜单 | 简化保留（去掉登录与会话栏） |
| `src/components/ChatPanel.vue` | 聊天主面板：顶栏、消息区、输入区、图片预览 | 保留 |
| `src/components/chat/ChatComposer.vue` | 输入框（Ctrl+Enter 发送） | 保留 |
| `src/components/chat/ChatMessages.vue` | 消息列表渲染（markdown / SmartCase 卡片 / 图片 / 操作栏） | 简化保留 |
| `src/components/chat/chatRendering.js` | markdown 安全渲染、图片 ID 识别、消息状态判断 | 简化保留 |
| `src/components/chat/EvidencePreview.vue` | 图片大图预览弹窗 | 保留 |
| `src/components/ProcessingStatus.vue` | 回答处理进度条（5 阶段） | 保留 |
| `src/components/SmartCaseResult.vue` | 相似个例 top3 结果卡片 + 综合研判 | 简化保留（去掉在线加载） |
| `src/api.js` | axios 封装 + SSE 流式 + 认证/会话/反馈接口 | 简化保留（只留 query/SSE） |
| `src/components/auth/*`（LoginScreen/UserMenu/useAuthSession） | JWT 登录与会话恢复 | **去掉** |
| `src/components/SessionList.vue` | 会话列表栏 | **去掉**（会话管理二期） |
| `src/messageVersions.js` | 回答多版本管理 | **去掉**（会话管理二期） |
| `src/components/AssistantMessageActions.vue` 等 | 重新生成 / 版本切换 / 反馈 | **去掉** |
| `src/components/PdfReportCard.vue` | PDF 报告卡片 | **去掉**（rebuild 无对应后端） |
| `src/styles/base.css`、`src/styles/answer-content.css` | 全局与回答内容样式 | 保留 |

### 2.2 rebuild 后端现状（对接面）

| 能力 | 现状 | 结论 |
| --- | --- | --- |
| 问答接口 | `POST /api/query`（非流式） | 保留（备用） |
| 流式接口 | `POST /api/query/stream`（SSE） | 对接主力 |
| SSE 事件 | `retrieval` → `delta`（按句）→ `done` | 事件名与旧前端 `metadata` 不一致，需前端适配 |
| 相似个例接口 | `POST /api/smart-case-match/search` | 保留（页面直调可复用） |
| 相似个例资产端点 | `/api/smart-case-match/assets/chunks/{id}` **不存在** | 一期前端不依赖 |
| 图片证据 | 检索返回 `images[].url`（对象存储预签名短链） | 浏览器可直接访问，无需额外端点 |
| 静态托管 | `main.py` 未挂载 `StaticFiles` | 需补充（生产） |
| 认证 | 无 JWT | 符合“先不做登录”的定位 |

## 三、移植方案

### 3.1 文件清单（目标 `frontend/` 结构）

```
frontend/
├── package.json               # 保留 evaluation-optimization 依赖（vue/element-plus/axios/marked/dompurify/vite）
├── vite.config.js             # 加 dev proxy：/api -> http://127.0.0.1:8000
├── index.html
├── src/
│   ├── main.js                # 挂 ElementPlus + 全局样式
│   ├── App.vue                # 简化：直接渲染 ChatPanel（全屏），不再有登录/会话栏
│   ├── api.js                 # 精简：仅 streamQuery + getApiErrorMessage + API_ORIGIN
│   ├── components/
│   │   ├── ChatPanel.vue
│   │   ├── ProcessingStatus.vue
│   │   ├── SmartCaseResult.vue
│   │   └── chat/
│   │       ├── ChatComposer.vue
│   │       ├── ChatMessages.vue
│   │       ├── chatRendering.js
│   │       └── EvidencePreview.vue
│   └── styles/
│       ├── base.css
│       └── answer-content.css
```

### 3.2 关键适配点（决定移植成败）

#### ① SSE 事件名适配（必须）

- rebuild `_encode_sse` 输出的事件 `data.type` 为 `retrieval` / `delta` / `done`；
- evaluation-optimization 前端 `parseSseEvent` 只识别 `metadata` / `delta` / `done` / `error`；
- **做法**：前端 `api.js` 的 `parseSseEvent` 增加分支：`data.type === "retrieval"` 与 `metadata` 等价处理（调用 `onMetadata`）。后端协议不动（rebuild 既有契约，前端是移植方）。

#### ② 消息对象字段映射（必须）

rebuild `retrieval` 载荷（`_compact_stream_payload`）与 evaluation-optimization 前端 ChatMessages 所需字段的映射：

| 前端消息字段 | rebuild 载荷来源 | 说明 |
| --- | --- | --- |
| `role` | 本地构造 | user / assistant |
| `content` | `delta.text` 累积 | 流式增量 |
| `status` | 本地：`streaming` → `running` → `completed` | 占位消息 `streaming`，收到 `retrieval` 后置 `running`，`done` 后置 `completed` |
| `progress` | 本地占位 | ProcessingStatus 用 |
| `agent_type` | `retrieval.matched_cases` 非空时置 `"smart_case_match"` | 触发 SmartCaseResult |
| `agent_result` | `{matched_cases, forecast_summary, forecast_tips}` | 直接透传 |
| `images` | `retrieval.images` | 图片预览用 |
| `citations` | `retrieval.citations` | 备用 |

> 注：rebuild `matched_cases` 元素结构与 evaluation-optimization SmartCaseResult 完全一致（rank/title/retrieval_score/date_range/source_pdf/disaster_types/affected_areas/match_reasons/key_references/key_differences + forecast_summary/forecast_tips），可直接渲染。

#### ③ SmartCaseResult 在线证据加载（一期裁剪）

- evaluation-optimization 的 SmartCaseResult 会调用 `fetchSmartCaseChunk('/smart-case-match/assets/chunks/{id}')` 和认证 blob 加载图片证据；
- rebuild **没有**这两个后端能力；
- **一期做法**：裁剪该组件的“文字证据/图片证据展开”交互，只保留静态展示（分数、匹配理由、参考经验文本、关键差异、综合研判）；
- **二期做法**：后端补 `GET /api/smart-case-match/assets/chunks/{chunk_id}` 与图片直链后，再恢复展开交互。

#### ④ 图片渲染（必须）

- `chatRendering.js` 的 `resolveMarkdownImage` 兜底路径 `/api/image-evidence/{id}` 在 rebuild 不存在；
- **做法**：删除该兜底，只从 `message.images` 中按 `image_id` 匹配；`EvidencePreview.assetUrl` 对绝对 URL 原样使用（rebuild 图片为预签名短链），相对路径再拼 `API_ORIGIN`。

#### ⑤ 请求体（必须）

- evaluation-optimization `streamQuery` payload 含 `session_id / message_id / regenerate_from_message_id` 等会话字段；
- rebuild `QueryRequest` 只接受 `{question, top_k, filters}`（`extra="forbid"`）；
- **做法**：`streamQuery` 只发 `{question, top_k: 10, filters: null}`，去掉会话相关字段。

#### ⑥ api.js 精简

- 去掉 `loginSession / refreshSession / logoutSession / fetchSessions / createSession / updateSessionTitle / fetchAuthenticatedBlob / downloadAuthenticatedFile / fetchSmartCaseChunk / 反馈接口`；
- 去掉 axios 请求/响应拦截器里的 token 刷新逻辑（`withCredentials` 保留与否均可，rebuild 无 Cookie 依赖）；
- `streamQuery` 的 token 过期定时器逻辑整体移除，保留 AbortController（停止生成）。

### 3.3 后端配套（本次改动很小）

1. **开发联调**：`vite.config.js` 增加 proxy，`/api` → `http://127.0.0.1:8000`，前端 `npm run dev` 直接联调 rebuild 后端；
2. **生产托管（可选，建议一并做）**：`backend/app/main.py` 挂载 `StaticFiles(directory=frontend/dist)` 并加 SPA fallback（`/` 返回 `index.html`），这样 `python -m uvicorn app.main:app --port 8000` 单进程即可同时服务页面与 API；
3. **不新增后端接口**：SSE 已足够，图片用预签名 URL。

## 四、App.vue 简化示意

```vue
<template>
  <ChatPanel
    :messages="messages"
    :loading="loading"
    @query="handleQuery"
  />
</template>
```

- `handleQuery`：本地 push user 消息 + 空 assistant 占位 → `streamQuery` 逐事件填充（onMetadata 映射 agent_result/images/citations，onDelta 追加 content，onDone 收尾）；
- 不涉及会话创建、重生成、版本切换；
- 页面刷新后历史清空（无持久化，符合一期范围）。

## 五、验收标准

1. `npm run dev`（或生产构建 + 后端托管）能打开对话页面，无登录界面；
2. 输入普通问题（如“2025 年 7 月有几次暴雨”）：
   - 出现“正在理解问题 / 检索证据 / 等待回答 / 输出”进度；
   - 回答以 markdown 流式渲染，图片 ID 可点击预览；
3. 输入相似个例问题（如“晋东南暖区暴雨像历史上哪几次”）：回答下方出现 **top3 相似个例卡片**（分数、匹配理由、参考经验、关键差异、综合研判）；
4. 无 `matched_cases` 时不出卡片，仅 markdown 回答（与当前后端行为一致）；
5. 生成过程中再次发送被禁用；网络异常给出可读错误提示。

## 六、二期展望（不在本次范围）

- JWT 登录与用户体系；
- 会话列表 / 历史消息 / 回答多版本（`messageVersions.js` 可再引入）；
- 相似个例资产端点（chunk 正文、图片直链）后恢复 SmartCaseResult 在线证据展开；
- PDF 报告导出卡片；
- `query_summary` 透传（SmartCaseResult 顶部查询概览），需后端在 SSE 透传时补充。

## 七、风险与可行性

| 项 | 评估 |
| --- | --- |
| 改动量 | 前端新增约 10 个文件（多数直接复用），后端仅 1 处静态托管（可选） |
| 风险 | 低：SSE 事件名与请求体两个适配点已定位；SmartCaseResult 在线加载已裁剪 |
| 兼容性 | 不动后端问答协议；`/api/query` 非流式接口保持可用 |
| 收益 | 立刻获得可用的对话页面，支撑后续相似个例、会话管理等迭代 |
