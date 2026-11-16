// rebuild 聊天页 API 封装（精简版）。
// 对比 evaluation-optimization：去掉 JWT 认证、会话管理、PDF 报告、
// 相似个例资产等接口，只保留 SSE 流式问答与统一错误文案。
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
  if (data.type === "done") await handlers.onDone?.(data);
  if (data.type === "error") {
    const error = new Error(data.message || "回答生成失败");
    error.code = "STREAM_ERROR";
    throw error;
  }
};

// 流式请求：POST /api/query/stream，逐事件回调；支持外部 AbortController 中断。
export const streamQuery = async (payload, handlers = {}, options = {}) => {
  const controller = new AbortController();
  const externalSignal = options.signal;
  let aborted = false;

  const abortFromExternal = () => {
    aborted = true;
    controller.abort(externalSignal?.reason);
  };
  if (externalSignal) {
    if (externalSignal.aborted) abortFromExternal();
    else externalSignal.addEventListener("abort", abortFromExternal, { once: true });
  }

  try {
    const response = await fetch(`${API_BASE_URL}/query/stream`, {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok || !response.body) {
      throw await createResponseError(response);
    }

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
