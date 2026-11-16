<template>
  <!-- 刷新后静默恢复登录态期间显示占位，避免闪烁。 -->
  <div v-if="restoring" class="boot-screen">
    <span class="boot-weather" aria-hidden="true">🌦️</span>
    <p>正在恢复登录状态…</p>
  </div>

  <LoginScreen
    v-else-if="!isAuthenticated"
    :loading="submitting"
    :error="error"
    @submit="handleAuthSubmit"
  />

  <el-container v-else class="app-shell">
    <SessionList
      class="session-side"
      :sessions="sessions"
      :active-session-id="activeSessionId"
      :loading="sessionLoading"
      :collapsed="sidebarCollapsed"
      @new-session="handleNewSession"
      @select-session="handleSwitchSession"
      @delete-session="handleDeleteSession"
      @toggle-collapse="sidebarCollapsed = !sidebarCollapsed"
    />
    <el-main class="main">
      <UserMenu
        class="user-menu"
        :user="user"
        @logout="handleLogout"
        @memories="memoryDialogVisible = true"
      />
      <ChatPanel
        :messages="messages"
        :loading="queryLoading"
        @query="handleQuery"
      />
    </el-main>
    <MemoryManager :visible="memoryDialogVisible" @close="memoryDialogVisible = false" />
  </el-container>
</template>

<script setup>
import { onMounted, ref } from "vue";
import { ElMessage } from "element-plus";
import ChatPanel from "./components/ChatPanel.vue";
import SessionList from "./components/SessionList.vue";
import LoginScreen from "./components/auth/LoginScreen.vue";
import UserMenu from "./components/auth/UserMenu.vue";
import MemoryManager from "./components/MemoryManager.vue";
import { useAuthSession } from "./components/auth/useAuthSession";
import {
  deleteSession,
  fetchSessionMessages,
  flushSession,
  getApiErrorMessage,
  listSessions,
  streamQuery,
} from "./api";

const {
  user,
  restoring,
  submitting,
  error,
  isAuthenticated,
  restore,
  login,
  register,
  logout,
} = useAuthSession();

const messages = ref([]);
const queryLoading = ref(false);
const sessions = ref([]);
const activeSessionId = ref("");
const sessionLoading = ref(false);
const sidebarCollapsed = ref(false);
const memoryDialogVisible = ref(false);
let activeStreamController = null;

onMounted(async () => {
  const ok = await restore();
  if (ok) loadSessions();
});

// 登录 / 注册统一入口：LoginScreen 通过 mode 区分。
const handleAuthSubmit = async (credentials) => {
  try {
    if (credentials.mode === "register") {
      await register(credentials);
      ElMessage.success("注册成功，欢迎使用");
    } else {
      await login(credentials);
    }
    loadSessions();
  } catch (authError) {
    // 错误文案已由 useAuthSession 写入 error，这里只做非阻塞提示。
    ElMessage.error(getApiErrorMessage(authError, "操作失败"));
  }
};

const handleLogout = async () => {
  abortActiveStream();
  await flushCurrentSession();
  await logout();
  messages.value = [];
  sessions.value = [];
  activeSessionId.value = "";
  queryLoading.value = false;
};

const loadSessions = async () => {
  sessionLoading.value = true;
  try {
    const data = await listSessions();
    sessions.value = data.sessions || [];
  } catch (error) {
    ElMessage.error(`加载会话失败：${getApiErrorMessage(error)}`);
  } finally {
    sessionLoading.value = false;
  }
};

// 强制把当前会话写缓冲落库（切换/离开/删除前调用，幂等；失败不阻塞）。
const flushCurrentSession = async () => {
  if (!activeSessionId.value) return;
  try {
    await flushSession(activeSessionId.value);
  } catch {
    // 落库失败不阻塞界面操作。
  }
};

// 把数据库消息（含 metadata）映射为前端渲染所需的消息结构。
const mapStoredMessage = (message, index = 0) => {
  const metadata = message.metadata || {};
  const mapped = {
    local_id:
      message.message_id != null ? `db-${message.message_id}` : `pending-${index}`,
    role: message.role,
    content: message.content,
    status: "completed",
    progress: null,
  };
  if (metadata.agent_runs?.length) mapped.agent_runs = metadata.agent_runs;
  if (metadata.delegation_replies?.length) mapped.delegation_replies = metadata.delegation_replies;
  if (metadata.web_search) mapped.web_search = true;
  if (metadata.citations?.length) mapped.citations = metadata.citations;
  if (metadata.images?.length) mapped.images = metadata.images;
  if (metadata.matched_cases?.length) {
    mapped.agent_type = "smart_case_match";
    mapped.agent_result = {
      matched_cases: metadata.matched_cases,
      forecast_summary: metadata.forecast_summary || {},
      forecast_tips: metadata.forecast_tips || [],
    };
  }
  return mapped;
};

const loadSessionMessages = async (sessionId) => {
  try {
    const data = await fetchSessionMessages(sessionId);
    messages.value = (data.messages || []).map((msg, index) =>
      mapStoredMessage(msg, index)
    );
  } catch (error) {
    messages.value = [];
    ElMessage.error(`加载历史消息失败：${getApiErrorMessage(error)}`);
  }
};

const handleSwitchSession = async (sessionId) => {
  if (sessionId === activeSessionId.value || queryLoading.value) return;
  abortActiveStream();
  await flushCurrentSession();
  activeSessionId.value = sessionId;
  await loadSessionMessages(sessionId);
};

const handleNewSession = async () => {
  if (queryLoading.value) return;
  abortActiveStream();
  await flushCurrentSession();
  messages.value = [];
  activeSessionId.value = "";
  loadSessions();
};

const handleDeleteSession = async (sessionId) => {
  try {
    await deleteSession(sessionId);
  } catch (error) {
    ElMessage.error(`删除会话失败：${getApiErrorMessage(error)}`);
    return;
  }
  if (sessionId === activeSessionId.value) {
    activeSessionId.value = "";
    messages.value = [];
  }
  loadSessions();
};

// 本地追加一条消息（无会话持久化，刷新即清空，符合一期范围）。
const pushLocalMessage = (role, content) => {
  const message = {
    local_id: `local-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    role,
    content,
    status: role === "assistant" ? "streaming" : "completed",
    progress: role === "assistant" ? { stage: "understanding", message: "正在理解问题" } : null,
  };
  messages.value.push(message);
  // 关键：push 后必须从响应式数组取回元素（返回的是 reactive proxy），
  // 后续 content 增量赋值才能触发 Vue 模板更新；直接返回原始对象不会响应式。
  return messages.value[messages.value.length - 1];
};

// 把 rebuild 的 SSE retrieval 事件映射到前端消息字段。
const applyMetadata = (assistantMessage, payload) => {
  if (payload.matched_cases?.length) {
    assistantMessage.agent_type = "smart_case_match";
    assistantMessage.agent_result = {
      matched_cases: payload.matched_cases,
      forecast_summary: payload.forecast_summary || {},
      forecast_tips: payload.forecast_tips || [],
    };
  }
  if (payload.images?.length) assistantMessage.images = payload.images;
  if (payload.citations?.length) assistantMessage.citations = payload.citations;
  if (payload.agent_runs?.length) assistantMessage.agent_runs = payload.agent_runs;
  if (payload.web_search) assistantMessage.web_search = true;
  if (payload.delegation_replies?.length) assistantMessage.delegation_replies = payload.delegation_replies;
  assistantMessage.status = "running";
  // 检索完成进入生成阶段：清掉 agent 阶段详情，避免与回答流混淆。
  assistantMessage.progress = { stage: "streaming", message: "正在整理回答" };
};

// 把实时 Agent 执行事件翻译为可读的"当前处理阶段"详情。
const describeAgentEvent = (event) => {
  const status = String(event?.status || "");
  if (status !== "running") return "";
  const type = String(event?.type || "");
  const agent = String(event?.agent || "");
  const tool = String(event?.tool || "");
  if (type === "plan") return "正在制定执行计划";
  if (type === "delegate") return `正在调用子 Agent：${agent || tool || "未知"}`;
  if (type === "tool") return `正在调用工具：${tool || "未知"}`;
  // B3：LLM 长生成（计划/子 Agent 报告）期间也实时反馈，避免“静止等待”。
  if (type === "generating") {
    if (agent && agent !== "supervisor") return `正在生成 ${agent} 的回复…`;
    return "正在生成回答…";
  }
  return `正在执行 ${type || "任务"}`;
};

const abortActiveStream = () => {
  if (!activeStreamController) return;
  activeStreamController.abort();
  activeStreamController = null;
  queryLoading.value = false;
};

const handleStreamFailure = (assistantMessage, error) => {
  assistantMessage.status = "completed";
  if (error?.code === "AUTH_EXPIRED") {
    assistantMessage.content = "登录已过期，请重新登录";
    return;
  }
  assistantMessage.content =
    (assistantMessage.content || "") + `\n\n**回答生成失败**：${getApiErrorMessage(error)}`;
};

const streamAssistantAnswer = async (question, assistantMessage) => {
  const controller = new AbortController();
  activeStreamController = controller;
  try {
    await streamQuery(
      { question, top_k: 10, filters: null, session_id: activeSessionId.value || undefined },
      {
        onStart: () => {
          // B1：首帧 start 回执，确保页面立即处于“正在理解问题”状态。
          if (assistantMessage.progress?.stage === "understanding") {
            assistantMessage.progress = {
              stage: "understanding",
              message: "正在理解问题",
            };
          }
        },
        onMetadata: (payload) => applyMetadata(assistantMessage, payload),
        onAgentEvent: (event) => {
          // 第二层：实时 Agent 执行事件按 event_id 去重追加到执行流面板。
          // 同一工具的 running/completed 合并为一条（原地替换），
          // retrieval 到达后由 applyMetadata 用权威 agent_runs 整体覆盖对齐。
          const runs = assistantMessage.agent_runs || [];
          const index = runs.findIndex(
            (run) => run.event_id && run.event_id === event.event_id
          );
          if (index >= 0) runs.splice(index, 1, event);
          else runs.push(event);
          assistantMessage.agent_runs = [...runs];
          // 第一层：处理中状态显示"当前正在做什么"（调用哪个子 Agent / 工具）。
          const detail = describeAgentEvent(event);
          if (detail && assistantMessage.progress) {
            assistantMessage.progress = { ...assistantMessage.progress, detail };
          }
        },
        onDelta: (text) => {
          assistantMessage.content += text;
        },
        onAnswerReset: () => {
          // 仅异常/降级路径触发，避免把不可信草稿与最终 answer 混在一起。
          assistantMessage.content = "";
        },
        onDone: (payload) => {
          assistantMessage.status = "completed";
          assistantMessage.progress = null;
          // P2：done 事件回传 session_id，记住当前会话并刷新列表。
          if (payload?.session_id && payload.session_id !== activeSessionId.value) {
            activeSessionId.value = payload.session_id;
            loadSessions();
          }
        },
      },
      { signal: controller.signal }
    );
  } catch (error) {
    handleStreamFailure(assistantMessage, error);
  } finally {
    if (activeStreamController === controller) activeStreamController = null;
    queryLoading.value = false;
  }
};

// 所有自然语言问题共用一个 SSE 入口，由后端按意图路由到普通 RAG 或相似个例匹配。
const handleQuery = async (question) => {
  const text = String(question || "").trim();
  if (!text || queryLoading.value) return;
  pushLocalMessage("user", text);
  const assistantMessage = pushLocalMessage("assistant", "");
  queryLoading.value = true;
  await streamAssistantAnswer(text, assistantMessage);
};

defineExpose({ abortActiveStream });
</script>

<style scoped>
.boot-screen {
  align-items: center;
  background: #fbfbfa;
  color: #74746e;
  display: flex;
  flex-direction: column;
  font-size: 13px;
  gap: 10px;
  height: 100vh;
  justify-content: center;
}

.boot-weather {
  font-size: 26px;
}

.app-shell {
  background: #fbfbfa;
  color: #292927;
  height: 100vh;
  overflow: hidden;
}

.session-side {
  flex: 0 0 236px;
  min-height: 0;
}

.main {
  flex: 1;
  height: 100vh;
  min-height: 0;
  min-width: 0;
  overflow: hidden;
  padding: 0;
  position: relative;
}

.user-menu {
  position: absolute;
  right: 18px;
  top: 12px;
  z-index: 20;
}
</style>
