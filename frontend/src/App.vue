<template>
  <el-container class="app-shell">
    <el-main class="main">
      <ChatPanel
        :messages="messages"
        :loading="queryLoading"
        @query="handleQuery"
      />
    </el-main>
  </el-container>
</template>

<script setup>
import { ref } from "vue";
import { ElMessage } from "element-plus";
import ChatPanel from "./components/ChatPanel.vue";
import { getApiErrorMessage, streamQuery } from "./api";

const messages = ref([]);
const queryLoading = ref(false);
let activeStreamController = null;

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
  assistantMessage.progress = { stage: "streaming", message: "正在整理回答" };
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
      { question, top_k: 10, filters: null },
      {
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
        },
        onDelta: (text) => {
          assistantMessage.content += text;
        },
        onDone: () => {
          assistantMessage.status = "completed";
          assistantMessage.progress = null;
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
.app-shell {
  background: #fbfbfa;
  color: #292927;
  height: 100vh;
  overflow: hidden;
}

.main {
  height: 100vh;
  min-height: 0;
  min-width: 0;
  overflow: hidden;
  padding: 0;
}
</style>
