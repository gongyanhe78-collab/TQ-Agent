<template>
<el-container class="app-shell">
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
        @admin="handleAdmin"
      />
      <QuotaCard class="quota-card" />
      <ChatPanel
        :messages="displayMessages"
        :loading="queryLoading"
        :session-id="activeSessionId"
        @query="handleQuery"
        @stop="handleStop"
        @regenerate="handleRegenerate"
        @select-version="handleSelectVersion"
      />
    </el-main>
    <MemoryManager :visible="memoryDialogVisible" @close="memoryDialogVisible = false" />
  </el-container>
</template>

<script setup>

import { computed, onBeforeUnmount, onMounted, reactive, ref } from "vue";
import { ElMessage } from "element-plus";
import ChatPanel from "../components/ChatPanel.vue";
import SessionList from "../components/SessionList.vue";
import LoginScreen from "../components/auth/LoginScreen.vue";
import UserMenu from "../components/auth/UserMenu.vue";
import QuotaCard from "../components/QuotaCard.vue";
import router from "../router";
import MemoryManager from "../components/MemoryManager.vue";
import { useAuthSession } from "../components/auth/useAuthSession";
import { buildDisplayedMessages, resolveVersionGroup } from "../messageVersions";
import {
  deleteSession,
  extractSession,
  fetchSessionMessages,
  flushSession,
  getApiErrorMessage,
  listSessions,
  streamQuery,
} from "../api";

const {
  user,
  logout,
} = useAuthSession();

const messages = ref([]);
// 每个回答组只记录当前查看下标，数据库中的各版本仍完整保留。
const selectedVersionByGroup = reactive({});
// 同组回答折叠为单个展示槽，默认展示最新版本（切换时由 handleSelectVersion 更新）。
const displayMessages = computed(() =>
  buildDisplayedMessages(messages.value, selectedVersionByGroup)
);
const queryLoading = ref(false);
const sessions = ref([]);
const activeSessionId = ref("");
// 长期画像空闲提取：最后一次交互时间与上次提取时间（毫秒时间戳）。
const lastInteractionAt = ref(Date.now());
const lastExtractAt = ref(0);
let idleTimer = null;
// 空闲触发延迟（秒），与后端 MEMORY_EXTRACT_IDLE_SECONDS 默认值一致。
const PROFILE_EXTRACT_IDLE_SECONDS = 120;
const sessionLoading = ref(false);
const sidebarCollapsed = ref(false);
const memoryDialogVisible = ref(false);
let activeStreamController = null;
// 用户是否主动点击了"停止"：用于区分正常中断与请求失败，避免误报"回答生成失败"。
let userStopped = false;

onMounted(() => {
  loadSessions();
  // 空闲定时：当前会话最后交互超过阈值后，异步触发画像提取（不阻塞聊天）。
  idleTimer = setInterval(() => {
    if (!activeSessionId.value || queryLoading.value) return;
    const now = Date.now();
    if (now - lastInteractionAt.value < PROFILE_EXTRACT_IDLE_SECONDS * 1000) return;
    if (now - lastExtractAt.value < PROFILE_EXTRACT_IDLE_SECONDS * 1000) return;
    lastExtractAt.value = now;
    extractSession(activeSessionId.value).catch(() => {
      // 提取失败静默，等待下一次空闲触发重试。
    });
  }, 30 * 1000);
});

onBeforeUnmount(() => {
  if (idleTimer) clearInterval(idleTimer);
});

// 进入管理员后台（App 级路由守卫会再次校验角色）。
const handleAdmin = () => {
  router.push("/admin");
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
  // 消息级操作与版本组字段：message_id 来自 PG，feedback 由列表接口按客户端回填。
  mapped.message_id = message.message_id ?? null;
  mapped.feedback = message.feedback || "none";
  mapped.feedback_reason = message.feedback_reason || "";
  mapped.reports = metadata.reports || [];
  mapped.version_group_id = metadata.version_group_id || "";
  mapped.version = metadata.version || 1;
  mapped.regenerated_from_message_id = metadata.regenerated_from_message_id || null;
  mapped.regeneration_instruction = metadata.regeneration_instruction || "";
  mapped.source_user_message_id = metadata.source_user_message_id || null;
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
    // 重新进入会话时默认展示每组最新版本。
    for (const key of Object.keys(selectedVersionByGroup)) delete selectedVersionByGroup[key];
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
    message_id: null,
    feedback: "none",
    feedback_reason: "",
    reports: [],
    version_group_id: "",
    version: 1,
    regenerated_from_message_id: null,
    regeneration_instruction: "",
    source_user_message_id: null,
  };
  messages.value.push(message);
  // 关键：push 后必须从响应式数组取回元素（返回的是 reactive proxy），
  // 后续 content 增量赋值才能触发 Vue 模板更新；直接返回原始对象不会响应式。
  return messages.value[messages.value.length - 1];
};

// 合并实时执行事件与最终 agent_runs：实时事件（含 event_id/type 的 plan/delegate/tool）
// 与 record_run 审计记录（run_id/type=agent）按稳定键去重合并。
// 此前 applyMetadata 用最终 agent_runs 整体覆盖，会把实时执行明细冲掉，
// 导致执行流面板只剩 0 条记录；合并后两者并存且最终记录优先覆盖同键项。
const runKey = (run) =>
  run.event_id || run.run_id || `${run.type}:${run.agent}:${run.tool}`;
const mergeAgentRuns = (existing = [], incoming = []) => {
  const map = new Map();
  for (const run of existing) map.set(runKey(run), run);
  for (const run of incoming) map.set(runKey(run), run);
  return [...map.values()];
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
  if (payload.agent_runs?.length) {
    assistantMessage.agent_runs = mergeAgentRuns(
      assistantMessage.agent_runs,
      payload.agent_runs
    );
  }
  if (payload.web_search) assistantMessage.web_search = true;
  if (payload.delegation_replies?.length) assistantMessage.delegation_replies = payload.delegation_replies;
  // P3：后端在 retrieval 阶段即可回传消息编号与版本信息，提前启用消息操作。
  if (payload.message_id) assistantMessage.message_id = payload.message_id;
  if (payload.version_group_id) assistantMessage.version_group_id = payload.version_group_id;
  if (payload.version) assistantMessage.version = payload.version;
  if (payload.regenerated_from_message_id) {
    assistantMessage.regenerated_from_message_id = payload.regenerated_from_message_id;
  }
  if (payload.regeneration_instruction != null) {
    assistantMessage.regeneration_instruction = payload.regeneration_instruction;
  }
  if (payload.source_user_message_id) {
    assistantMessage.source_user_message_id = payload.source_user_message_id;
  }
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
  // 细粒度进度事件（如相似个例匹配 8 节点图内部"正在提炼第 2/3 个相似个例"）。
  if (type === "progress") {
    const message = String(event?.message || "").trim();
    if (message) return message;
    return `正在执行 ${agent || "子 Agent"} 内部流程…`;
  }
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

// 用户点击"停止"：置主动停止标志并中断当前 SSE 流，保留已生成内容。
const handleStop = () => {
  userStopped = true;
  abortActiveStream();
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

const streamAssistantAnswer = async (question, assistantMessage, extraPayload = {}) => {
  const controller = new AbortController();
  activeStreamController = controller;
  try {
    await streamQuery(
      { question, top_k: 10, filters: null, session_id: activeSessionId.value || undefined, ...extraPayload },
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
          // 细粒度进度事件（type=progress）：只更新"当前正在做什么"一行，
          // 不写入执行流面板（避免把瞬时阶段堆进 agent_runs 污染历史明细）。
          if (event?.type === "progress") {
            const detail = describeAgentEvent(event);
            if (detail && assistantMessage.progress) {
              assistantMessage.progress = { ...assistantMessage.progress, detail };
            }
            return;
          }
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
          // 兜底：若 done 事件携带最终 answer（后端润色后的权威正文）则覆盖流式草稿，
          // 避免思考过程残留在页面；当前 done 不含 answer，仅作防御性兜底。
          if (payload?.answer) assistantMessage.content = payload.answer;
          // P3：done 回传消息编号与版本信息，供消息操作与版本折叠使用。
          if (payload?.message_id) assistantMessage.message_id = payload.message_id;
          if (payload?.version_group_id) assistantMessage.version_group_id = payload.version_group_id;
          if (payload?.version) assistantMessage.version = payload.version;
          if (payload?.regenerated_from_message_id != null) {
            assistantMessage.regenerated_from_message_id = payload.regenerated_from_message_id;
          }
          if (payload?.regeneration_instruction != null) {
            assistantMessage.regeneration_instruction = payload.regeneration_instruction;
          }
          if (payload?.source_user_message_id != null) {
            assistantMessage.source_user_message_id = payload.source_user_message_id;
          }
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
    if (userStopped || error?.name === "AbortError") {
      // 主动停止：保留已生成的半段回答并标记 stopped，不当作失败处理。
      assistantMessage.status = "stopped";
      assistantMessage.progress = null;
      if (!(assistantMessage.content || "").trim()) {
        assistantMessage.content = "已停止生成。";
      } else {
        assistantMessage.content += "\n\n（已停止生成）";
      }
    } else {
      handleStreamFailure(assistantMessage, error);
    }
  } finally {
    if (activeStreamController === controller) activeStreamController = null;
    queryLoading.value = false;
    lastInteractionAt.value = Date.now();
  }
};

// 所有自然语言问题共用一个 SSE 入口，由后端按意图路由到普通 RAG 或相似个例匹配。
const handleQuery = async (question) => {
  const text = String(question || "").trim();
  if (!text || queryLoading.value) return;
  userStopped = false;
  pushLocalMessage("user", text);
  lastInteractionAt.value = Date.now();
  const assistantMessage = pushLocalMessage("assistant", "");
  queryLoading.value = true;
  await streamAssistantAnswer(text, assistantMessage);
};

// 按"需要改进"原因或直接按钮重新生成：同组版本号 +1，后端按消息 ID 找回原问题。
const handleRegenerate = async (request) => {
  const message = request?.message || request;
  const instruction = String(request?.instruction || "").trim();
  if (queryLoading.value || !message?.message_id || !activeSessionId.value) return;
  const assistantMessage = pushLocalMessage("assistant", "");
  assistantMessage.regenerated_from_message_id = message.message_id;
  assistantMessage.version_group_id =
    message.version_group_id ||
    resolveVersionGroup(
      message,
      new Map(
        messages.value
          .filter((item) => item.message_id)
          .map((item) => [item.message_id, item])
      )
    );
  assistantMessage.version =
    Number(message.version_navigation?.total || message.version || 1) + 1;
  // 新版本生成时回到该组最新答案；用户之后仍可通过 1 / N 导航查看旧版本。
  delete selectedVersionByGroup[assistantMessage.version_group_id];
  await streamAssistantAnswer("重新生成原回答", assistantMessage, {
    regenerate_from_message_id: message.message_id,
    regeneration_instruction: instruction,
  });
};

// 切换某回答组当前查看的版本下标（1 / N 导航）。
const handleSelectVersion = ({ groupId, index }) => {
  if (!groupId || !Number.isInteger(index)) return;
  selectedVersionByGroup[groupId] = index;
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

.quota-card {
  position: absolute;
  right: 190px;
  top: 12px;
  z-index: 20;
}

@media (max-width: 760px) {
  .quota-card {
    display: none;
  }
}

</style>
