<template>
  <div class="agent-flow">
    <button class="agent-flow-toggle" type="button" @click="open = !open">
      <span class="flow-title">{{ flowTitle }}</span>
      <span class="badge" :class="{ 'badge-running': running && !totalCount }">{{ badgeText }}</span>
      <span class="chevron">{{ open ? "▾" : "▸" }}</span>
    </button>
    <div v-if="open" class="agent-flow-body">
      <p
        v-if="running && !execRuns.length && !replies.length"
        class="flow-placeholder"
      >
        正在执行 Agent 流程，完成后将在这里展示规划、委派与工具调用明细。
      </p>
      <section v-if="planSteps.length" class="flow-section">
        <h4 class="flow-heading">📋 规划</h4>
        <ol class="plan-list">
          <li v-for="(step, index) in planSteps" :key="index">
            {{ todoText(step) }}
          </li>
        </ol>
      </section>

      <section v-if="execRuns.length" class="flow-section">
        <h4 class="flow-heading">🔧 执行步骤（委派与工具调用）</h4>
        <ul class="run-list">
          <li v-for="(run, index) in execRuns" :key="index" class="run-item">
            <span
              class="run-status"
              :class="{ 'run-status-running': run.status === 'running' }"
            >
              <span v-if="run.status === 'running'" class="spinner" />
              <span v-else class="run-check">✓</span>
            </span>
            <template v-if="run.type === 'delegate'">
              <span class="tag tag-delegate">{{ runLabel(run) }} {{ run.agent }}</span>
              <span class="run-desc">{{ run.task }}</span>
            </template>
            <template v-else-if="run.type === 'tool'">
              <span class="tag tag-tool">{{ runLabel(run) }} {{ run.tool }}</span>
              <span class="run-desc">{{ argsText(run.args) }}</span>
            </template>
            <template v-else-if="run.type === 'plan'">
              <span class="tag tag-plan">{{ runLabel(run) }}</span>
              <span class="run-desc">{{ todoText(run.todos) }}</span>
            </template>
          </li>
        </ul>
        <p v-if="running && execRuns.length" class="flow-running-line">
          <span class="spinner" /> Agent 正在执行下一步…
        </p>
      </section>

      <section v-if="replies.length" class="flow-section">
        <h4 class="flow-heading">💬 子 Agent 回复</h4>
        <div
          v-for="(reply, index) in replies"
          :key="index"
          class="reply-item"
        >
          <div class="reply-head">
            <span class="tag tag-agent">{{ reply.agent }}</span>
            <button
              class="reply-toggle"
              type="button"
              @click="toggleReply(index)"
            >
              {{ openReplyIndex === index ? "收起" : "展开" }}
            </button>
          </div>
          <div
            v-if="openReplyIndex === index"
            class="markdown-body reply-body"
            v-html="renderMarkdown(reply.reply)"
          />
        </div>
      </section>
    </div>
  </div>
</template>

<script setup>
import { computed, ref, watch } from "vue";
import { renderMarkdown } from "./chatRendering";

const props = defineProps({
  runs: {
    type: Array,
    default: () => [],
  },
  delegationReplies: {
    type: Array,
    default: () => [],
  },
  // 处理中标记：等待期间折叠行显示"正在执行"一行，完成后自动切换为执行明细。
  running: {
    type: Boolean,
    default: false,
  },
});

const open = ref(false);
const openReplyIndex = ref(-1);

// 运行期自动展开：进入处理中状态即展开面板，让用户无需点击即可看到逐行调用。
// immediate=true：组件挂载时 running 已是 true（初始就处理中），必须立即展开一次。
watch(
  () => props.running,
  (running) => {
    if (running) open.value = true;
  },
  { immediate: true }
);

const toggleReply = (index) => {
  openReplyIndex.value = openReplyIndex.value === index ? -1 : index;
};

// 只展示 plan / delegate / tool 三类，忽略其它审计记录。
const execRuns = computed(() =>
  (props.runs || []).filter((run) =>
    ["plan", "delegate", "tool"].includes(run.type)
  )
);

const planSteps = computed(() =>
  (props.runs || []).filter((run) => run.type === "plan")
);

const replies = computed(() => props.delegationReplies || []);

const totalCount = computed(
  () => execRuns.value.length + replies.value.length
);

// 运行中且尚无任何执行记录时，折叠行只显示一行"正在执行"；有明细后恢复常规标题。
const flowTitle = computed(() =>
  props.running && !totalCount.value ? "🔄 Agent 正在执行…" : "Agent 执行流程"
);

const badgeText = computed(() =>
  props.running && !totalCount.value ? "…" : String(totalCount.value)
);

const todoText = (todos) => {
  if (Array.isArray(todos)) {
    return todos
      .map((item) => (typeof item === "string" ? item : item?.content || ""))
      .filter(Boolean)
      .join("；");
  }
  if (todos && typeof todos === "object") {
    return todos.content || JSON.stringify(todos);
  }
  return String(todos || "");
};

// 行文案随状态变化：运行中“正在…”，完成后“已…”。
const runLabel = (run) => {
  if (run.type === "delegate")
    return run.status === "completed" ? "已完成委派" : "正在委派";
  if (run.type === "tool")
    return run.status === "completed" ? "已调用" : "正在调用";
  return run.status === "completed" ? "已规划" : "正在规划";
};

const argsText = (args) => {
  if (!args) return "";
  try {
    const entries = Object.entries(args)
      .filter(([, value]) => value !== null && value !== undefined)
      .map(([key, value]) => {
        const text =
          typeof value === "string"
            ? value
            : Array.isArray(value)
              ? value.join(",")
              : JSON.stringify(value);
        return `${key}=${text}`;
      });
    return entries.join("，");
  } catch {
    return "";
  }
};
</script>

<style scoped>
.agent-flow {
  margin-top: 12px;
  border: 1px solid #e4e4e0;
  border-radius: 10px;
  background: #fafaf8;
}

.agent-flow-toggle {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  padding: 8px 12px;
  border: 0;
  background: transparent;
  cursor: pointer;
  font-size: 13px;
  color: #55554f;
  text-align: left;
}

.flow-title {
  font-weight: 600;
}

.badge {
  background: #e9ecef;
  border-radius: 10px;
  padding: 0 8px;
  font-size: 12px;
  color: #55554f;
}

.badge-running {
  background: #fde8d7;
  color: #c25e2e;
}

.run-status {
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  width: 16px;
}

.run-status-running {
  color: #4cb3a4;
}

.run-check {
  color: #4caf50;
  font-size: 12px;
}

/* 运行中转圈：保证“一直在动”的视觉反馈。 */
.spinner {
  display: inline-block;
  width: 12px;
  height: 12px;
  border: 2px solid #d4d4cf;
  border-top-color: #4cb3a4;
  border-radius: 50%;
  animation: agent-spin 0.8s linear infinite;
}

@keyframes agent-spin {
  to {
    transform: rotate(360deg);
  }
}

.flow-running-line {
  display: flex;
  align-items: center;
  gap: 6px;
  margin: 6px 0 0;
  font-size: 13px;
  color: #7c7c76;
}

.flow-placeholder {
  margin: 6px 0 2px;
  font-size: 13px;
  color: #8a8a84;
}

.chevron {
  margin-left: auto;
  color: #8a8a84;
}

.agent-flow-body {
  padding: 4px 12px 12px;
  border-top: 1px dashed #e4e4e0;
}

.flow-section {
  margin-top: 8px;
}

.flow-heading {
  margin: 0 0 4px;
  font-size: 13px;
  color: #44443f;
}

.plan-list {
  margin: 0 0 4px;
  padding-left: 18px;
  font-size: 13px;
  color: #44443f;
}

.run-list {
  list-style: none;
  margin: 0;
  padding: 0;
}

.run-item {
  display: flex;
  gap: 8px;
  align-items: baseline;
  padding: 3px 0;
  font-size: 13px;
}

.tag {
  flex-shrink: 0;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 12px;
  color: #fff;
}

.tag-delegate {
  background: #6c8ef0;
}

.tag-tool {
  background: #4cb3a4;
}

.tag-plan {
  background: #b08ae0;
}

.tag-agent {
  background: #f0a04c;
}

.run-desc {
  color: #4a4a45;
  overflow-wrap: anywhere;
}

.reply-item {
  margin-top: 6px;
  border: 1px solid #ececea;
  border-radius: 8px;
  background: #fff;
}

.reply-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 5px 8px;
}

.reply-toggle {
  border: 0;
  background: transparent;
  cursor: pointer;
  font-size: 12px;
  color: #8a8a84;
}

.reply-body {
  padding: 6px 10px 10px;
  font-size: 13px;
  color: #3a3a36;
}
</style>
