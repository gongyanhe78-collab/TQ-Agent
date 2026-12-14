// rebuild 聊天页 API 封装。
// 保留既有 SSE 流式问答与统一错误文案，并加入账号认证（JWT）：
// - access token 只保存在模块内存（不写 localStorage），页面刷新后靠 HttpOnly 刷新 Cookie 静默恢复；
// - 所有请求（含 streamQuery 的 fetch）带 Authorization: Bearer <access_token>；
// - 401 统一走刷新重试，刷新失败触发登录过期回调（setAuthExpiredHandler）。
// SSE 事件适配：rebuild 后端事件 type 为 retrieval/delta/done（旧版为 metadata），
// 此处把 retrieval 与 metadata 等价处理。

const normalizeOrigin = (value) =>
  String(value || "")
    .trim()
    .replace(/\/+$/, "");
const browserApiOrigin =
  typeof window !== "undefined"
    ? normalizeOrigin(window.localStorage.getItem("risk-api-origin"))
    : "";
const configuredApiOrigin = normalizeOrigin(import.meta.env.VITE_API_ORIGIN);

// 生产环境固定使用同源相对地址；开发环境可通过 Vite 环境变量切到联调后端。
export const API_ORIGIN = import.meta.env.DEV
  ? configuredApiOrigin || browserApiOrigin || "http://127.0.0.1:8000"
  : "";
export const API_BASE_URL = `${API_ORIGIN}/api`;

// ---------- 认证状态（纯内存） ----------
let accessToken = "";
let refreshInFlight = null;
let authExpiredHandler = null;
let authExpiredNotified = false;

const storeAuthSession = (data) => {
  accessToken = String(data?.access_token || "");
  authExpiredNotified = false;
  return data;
};

export const clearAccessToken = () => {
  accessToken = "";
  authExpiredNotified = false;
};

const notifyAuthExpired = () => {
  if (authExpiredNotified) return;
  authExpiredNotified = true;
  authExpiredHandler?.();
};

// 注册 401 过期回调，返回解绑函数，便于组件 onBeforeUnmount 清理。
export const setAuthExpiredHandler = (handler) => {
  authExpiredHandler = typeof handler === "function" ? handler : null;
  return () => {
    if (authExpiredHandler === handler) authExpiredHandler = null;
  };
};

// 单飞刷新：并发 401 只发一次 refresh 请求，其余等待同一结果。
const refreshAccessToken = async () => {
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = fetch(`${API_BASE_URL}/auth/refresh`, {
    method: "POST",
    credentials: "include",
    headers: { Accept: "application/json" },
  })
    .then(async (response) => {
      if (!response.ok) {
        throw await createResponseError(response);
      }
      return storeAuthSession(await response.json());
    })
    .finally(() => {
      refreshInFlight = null;
    });
  return refreshInFlight;
};

// 当前 access token 对应的 Authorization 头（无令牌时返回空对象）。
const authHeaders = () => (accessToken ? { Authorization: `Bearer ${accessToken}` } : {});

// 统一的 JSON 请求封装：带 Cookie 与 Bearer 头，401 时刷新重试一次。
const authFetch = async (path, { method = "GET", body = null, headers = {}, blob = false } = {}) => {
  const request = async () => {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      method,
      credentials: "include",
      headers: {
        Accept: blob ? "*/*" : "application/json",
        ...(body ? { "Content-Type": "application/json" } : {}),
        ...authHeaders(),
        ...headers,
      },
      body: body ? JSON.stringify(body) : undefined,
    });
    return response;
  };

  let response = await request();
  if (response.status === 401) {
    try {
      await refreshAccessToken();
      response = await request();
    } catch {
      clearAccessToken();
      notifyAuthExpired();
      throw new Error("登录已过期，请重新登录");
    }
  }
  if (!response.ok) {
    throw await createResponseError(response);
  }
  if (blob) return await response.blob();
  const payload = await response.json();
  return payload;
};

// ---------- 认证接口 ----------
export const loginSession = async (username, password) => {
  const data = await authFetch("/auth/login", {
    method: "POST",
    body: { username, password },
  });
  return storeAuthSession(data);
};

export const registerSession = async (username, password) => {
  const data = await authFetch("/auth/register", {
    method: "POST",
    body: { username, password },
  });
  return storeAuthSession(data);
};

// 页面刷新后用 HttpOnly 刷新 Cookie 静默恢复登录态。
export const refreshSession = async () => refreshAccessToken();

export const logoutSession = async () => {
  try {
    return await authFetch("/auth/logout", { method: "POST" });
  } finally {
    clearAccessToken();
  }
};

export const fetchCurrentUser = async () => authFetch("/auth/me");

// ---------- 会话接口（P2） ----------
export const listSessions = async () => authFetch("/sessions");

export const createSession = async (title = "") =>
  authFetch("/sessions", { method: "POST", body: { title } });

export const renameSession = async (sessionId, title) =>
  authFetch(`/sessions/${sessionId}`, { method: "PATCH", body: { title } });

export const deleteSession = async (sessionId) =>
  authFetch(`/sessions/${sessionId}`, { method: "DELETE" });

// 强制把写缓冲落库（切换/离开会话时调用，幂等）。
export const flushSession = async (sessionId) =>
  authFetch(`/sessions/${sessionId}/flush`, { method: "POST" });

// ---------- 长期记忆接口（P4） ----------
export const listMemories = async () => authFetch("/memories");

export const updateMemory = async (memoryId, payload) =>
  authFetch(`/memories/${memoryId}`, { method: "PATCH", body: payload });

export const deleteMemory = async (memoryId) =>
  authFetch(`/memories/${memoryId}`, { method: "DELETE" });

// 列表消息时带浏览器客户端编号，后端据此回填该客户端的反馈状态（刷新后恢复选中态）。
export const fetchSessionMessages = async (sessionId) => {
  const clientId = getFeedbackClientId();
  return authFetch(`/sessions/${sessionId}/messages?client_id=${encodeURIComponent(clientId)}`);
};

export const fetchSessionAgentRuns = async (sessionId) =>
  authFetch(`/sessions/${sessionId}/agent-runs`);

// ---------- 消息级操作（反馈 / 问题上报 / 共享 / 导出 PDF） ----------

// 浏览器端稳定客户端编号：反馈幂等与刷新恢复选中态使用。
export const getFeedbackClientId = () => {
  const key = "risk-feedback-client-id";
  let value = window.localStorage.getItem(key);
  if (!value) {
    value = `web-${crypto.randomUUID?.() || `${Date.now()}-${Math.random()}`}`;
    window.localStorage.setItem(key, value);
  }
  return value;
};

export const saveMessageFeedback = async (sessionId, messageId, payload) =>
  authFetch(`/sessions/${sessionId}/messages/${messageId}/feedback`, {
    method: "POST",
    body: payload,
  });

export const reportMessageIssue = async (sessionId, messageId, payload) =>
  authFetch(`/sessions/${sessionId}/messages/${messageId}/report`, {
    method: "POST",
    body: payload,
  });

export const shareMessage = async (sessionId, messageId) => {
  const data = await authFetch(`/sessions/${sessionId}/messages/${messageId}/share`, {
    method: "POST",
  });
  // 后端返回相对 /share/{token}，前端拼成完整 URL 供复制分享。
  const url = String(data?.share_url || "");
  if (url && !/^https?:\/\//i.test(url) && typeof window !== "undefined") {
    data.share_url = new URL(url, window.location.origin).toString();
  }
  return data;
};

export const revokeMessageShare = async (sessionId, messageId) =>
  authFetch(`/sessions/${sessionId}/messages/${messageId}/share`, { method: "DELETE" });

export const exportMessagePdf = async (sessionId, messageId) =>
  authFetch(`/sessions/${sessionId}/messages/${messageId}/export-pdf`, { method: "POST" });

// 资源地址可能来自持久化元数据，统一转换为认证客户端可复用的相对路径。
const toApiRequestPath = (value) => {
  const url = String(value || "").trim();
  if (/^https?:\/\//i.test(url)) return url;
  if (url.startsWith("/api/")) return url.slice(4);
  return url.startsWith("/") ? url : `/${url}`;
};

export const fetchAuthenticatedBlob = async (url) =>
  authFetch(toApiRequestPath(url), { blob: true });

// 使用浏览器原生下载能力，文件内容与缩略预览保持一致。
export const downloadAuthenticatedFile = async (url, filename) => {
  const blob = await fetchAuthenticatedBlob(url);
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = filename || "download";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(objectUrl);
};

// 统一把后端错误转为可展示文案，避免各页面自行猜测 401、403 和 404 的语义。
export const getApiErrorMessage = (error, fallback = "请求失败，请稍后重试") => {
  const status = Number(error?.status || error?.response?.status || 0);
  const detail = String(error?.detail || error?.response?.data?.detail || "").trim();
  if (status === 401) return detail || "登录已过期，请重新登录";
  if (status === 403) return detail || "没有权限执行此操作";
  if (status === 404) return detail || "资源不存在或无权访问";
  if (status >= 500) return detail || "服务暂时不可用，请稍后重试";
  return detail || String(error?.message || fallback);
};

const responseDetail = async (response) => {
  try {
    const payload = await response.json();
    return String(payload?.detail || payload?.message || "").trim();
  } catch {
    return "";
  }
};

const createResponseError = async (response) => {
  const detail = await responseDetail(response);
  const error = new Error(detail || `请求失败：${response.status}`);
  error.status = response.status;
  error.detail = detail;
  return error;
};

const parseSseEvent = async (event, handlers) => {
  const dataLine = event.split("\n").find((line) => line.startsWith("data: "));
  if (!dataLine) return;
  const data = JSON.parse(dataLine.slice(6));
  if (data.type === "start") {
    // B1：请求即刻回执——首帧 start 事件让页面立即进入“正在理解”状态。
    handlers.onStart?.(data);
  }
  if (data.type === "retrieval" || data.type === "metadata") {
    handlers.onMetadata?.(data);
  }
  if (data.type === "agent_event") {
    // 第二层：实时 Agent 执行事件（plan/delegate/tool），事件本体在 data.event 中。
    handlers.onAgentEvent?.(data.event || {});
  }
  if (data.type === "delta") {
    handlers.onDelta?.(data.text || "");
    // 主动让出一个浏览器渲染帧，避免连续 SSE 小块都在同一轮微任务中合并显示。
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  if (data.type === "answer_reset") {
    // 异常/降级对账：清空中途流式草稿，等待后端重放最终权威回答。
    handlers.onAnswerReset?.();
  }
  if (data.type === "done") await handlers.onDone?.(data);
  if (data.type === "error") {
    const error = new Error(data.message || "回答生成失败");
    error.code = "STREAM_ERROR";
    throw error;
  }
};

// 流式请求：POST /api/query/stream，逐事件回调；支持外部 AbortController 中断。
// 401 时先尝试刷新令牌重试一次，刷新失败则抛出 AUTH_EXPIRED。
export const streamQuery = async (payload, handlers = {}, options = {}) => {
  const externalSignal = options.signal;
  const openStream = async () => {
    const controller = new AbortController();
    const abortFromExternal = () => controller.abort(externalSignal?.reason);
    if (externalSignal) {
      if (externalSignal.aborted) abortFromExternal();
      else externalSignal.addEventListener("abort", abortFromExternal, { once: true });
    }
    const response = await fetch(`${API_BASE_URL}/query/stream`, {
      method: "POST",
      credentials: "include",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
        ...authHeaders(),
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    return { controller, externalSignal, abortFromExternal, response };
  };

  let { abortFromExternal, response } = await openStream();
  if (response.status === 401) {
    try {
      await refreshAccessToken();
      ({ abortFromExternal, response } = await openStream());
    } catch {
      clearAccessToken();
      notifyAuthExpired();
      throw new Error("登录已过期，请重新登录");
    }
  }
  if (!response.ok || !response.body) {
    throw await createResponseError(response);
  }

  try {
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split(/\r?\n\r?\n/);
      buffer = events.pop() || "";
      for (const event of events) {
        await parseSseEvent(event, handlers);
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) await parseSseEvent(buffer, handlers);
  } finally {
    if (externalSignal) externalSignal.removeEventListener("abort", abortFromExternal);
  }
};

// ---------- 综合分析主页（/api/dashboard） ----------
// 所有接口统一走 authFetch（带 Bearer 与 401 刷新重试）。

export const fetchDashboardOverview = async () => {
  return authFetch("/dashboard/overview");
};

export const fetchRegionHeat = async () => {
  return authFetch("/dashboard/region-heat");
};

export const fetchExtremes = async () => {
  return authFetch("/dashboard/extremes");
};

export const fetchRegionMatrix = async () => {
  return authFetch("/dashboard/region-matrix");
};

export const fetchWarningOverview = async (month) => {
  return authFetch(`/dashboard/warnings/overview?month=${encodeURIComponent(month)}`);
};

export const fetchWarningHeatmap = async (month) => {
  return authFetch(`/dashboard/warnings/heatmap?month=${encodeURIComponent(month)}`);
};

export const fetchWarningDetail = async (month, page = 1, pageSize = 20) => {
  return authFetch(
    `/dashboard/warnings/detail?month=${encodeURIComponent(month)}&page=${page}&page_size=${pageSize}`
  );
};

export const fetchWarningTrend = async () => {
  return authFetch("/dashboard/warnings/trend");
};

export const fetchTimeline = async () => {
  return authFetch("/dashboard/timeline");
};

export const fetchGallery = async (month = null, limit = 60) => {
  const query = month ? `?month=${encodeURIComponent(month)}&limit=${limit}` : `?limit=${limit}`;
  return authFetch(`/dashboard/gallery${query}`);
};

export const createMonthlyReport = async (month) => {
  return authFetch(`/dashboard/monthly-report?month=${encodeURIComponent(month)}`, {
    method: "POST",
  });
};

// 下载后端生成的文件（带登录态）：先取 Blob 再触发浏览器下载。
export const downloadDashboardFile = async (downloadPath) => {
  // 后端返回的 url 已含 /api 前缀（如 /api/dashboard/monthly-report/x.pdf），
  // authFetch 内部会再拼接 /api，这里先去掉前缀避免 /api/api 双重路径。
  const fetchPath = String(downloadPath || "").replace(/^\/api/, "");
  const blob = await authFetch(fetchPath, { blob: true });
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = String(downloadPath || "download").split("/").pop() || "download.pdf";
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(objectUrl);
  return blob;
};

// ---------- 管理员后台接口（/api/admin/*，需 admin/super_admin 角色） ----------
// 统一走 authFetch：自动带 Bearer 与 401 刷新重试；403 由后端返回并抛错。

export const fetchAdminUsers = async ({ keyword = "", limit = 50, offset = 0 } = {}) => {
  const params = new URLSearchParams({ limit, offset });
  if (keyword) params.set("keyword", keyword);
  return authFetch(`/admin/users?${params.toString()}`);
};

export const updateAdminUserRole = async (userId, role) =>
  authFetch(`/admin/users/${userId}/role`, { method: "PATCH", body: { role } });

export const updateAdminUserStatus = async (userId, status) =>
  authFetch(`/admin/users/${userId}/status`, { method: "PATCH", body: { status } });

export const fetchAdminAuditLogs = async ({ user_id = "", action = "", limit = 50, offset = 0 } = {}) => {
  const params = new URLSearchParams({ limit, offset });
  if (user_id) params.set("user_id", user_id);
  if (action) params.set("action", action);
  return authFetch(`/admin/audit-logs?${params.toString()}`);
};

export const fetchAdminMemories = async ({ limit = 50, offset = 0 } = {}) =>
  authFetch(`/admin/memories?limit=${limit}&offset=${offset}`);

export const deleteAdminMemory = async (userId) =>
  authFetch(`/admin/memories/${userId}`, { method: "DELETE" });

export const fetchAdminPrompts = async () => authFetch("/admin/prompts");

export const fetchAdminPromptVersions = async (name) =>
  authFetch(`/admin/prompts/${encodeURIComponent(name)}`);

export const publishAdminPrompt = async (name, content, params = {}) =>
  authFetch(`/admin/prompts/${encodeURIComponent(name)}/versions`, {
    method: "POST",
    body: { content, params },
  });

export const rollbackAdminPrompt = async (name, version) =>
  authFetch(`/admin/prompts/${encodeURIComponent(name)}/rollback`, {
    method: "POST",
    body: { version },
  });

export const setAdminPromptAb = async (name, abSplit) =>
  authFetch(`/admin/prompts/${encodeURIComponent(name)}/ab`, {
    method: "PATCH",
    body: { ab_split: abSplit },
  });

export const fetchAdminEvalTrends = async (limit = 50) =>
  authFetch(`/admin/evals/trends?limit=${limit}`);

export const fetchAdminMetricsSummary = async () => authFetch("/admin/metrics/summary");
