# -*- coding: utf-8 -*-
import pathlib

base = pathlib.Path('frontend')

# ---------- 3) chatRendering.js：删减版，去掉报告/消息操作/版本 ----------
chat_rendering = '''import DOMPurify from "dompurify";
import { marked } from "marked";

marked.setOptions({
  breaks: true,
  gfm: true,
});

// 图片 ID 按固定命名格式识别，不依赖当前回答附带的图片列表是否包含该资源。
const IMAGE_ID_PATTERN = /^.+-page-\\d{3}-(?:snapshot|image-\\d{3})$/;

const escapeHtml = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");

// 回答采用 GFM Markdown 渲染，清洗 HTML 后再写入页面，兼顾表格展示与内容安全。
export const renderMarkdown = (content) => {
  const markdown = String(content || "")
    .replace(
      /(\\*\\*|__)?对应图片ID[:：]?(\\*\\*|__)?[:：]?/g,
      (_match, open = "", close = "") => `${open}对应图片${close}`
    )
    .replace(/`([^`\\r\\n]+)`/g, (source, rawImageId) => {
      const imageId = rawImageId.trim();
      if (!IMAGE_ID_PATTERN.test(imageId)) return source;
      const safeImageId = escapeHtml(imageId);
      return `<a href="#" class="markdown-image-id" data-image-id="${safeImageId}" role="button" aria-label="查看图片 ${safeImageId}"><code>${safeImageId}</code></a>`;
    });

  return DOMPurify.sanitize(marked.parse(markdown), {
    ADD_ATTR: ["data-image-id", "role", "aria-label"],
  });
};

// 后端 retrieval 阶段使用 running，前端占位消息使用 streaming，两者都属于处理中状态。
export const isProcessingMessage = (message) =>
  Boolean(
    message?.role === "assistant" &&
    (message.status === "streaming" || message.status === "running")
  );

// 相似个例的回答同时展示结构化卡片与 markdown 文本，均保留。
export const showTextContent = (message) => Boolean(message?.content);

// 柱状图以当前结果中的最大值为基准计算相对宽度。
export const barPercent = (value, items = []) => {
  const maximum = Math.max(...items.map((item) => Number(item.value) || 0), 1);
  return Math.max(2, Math.round(((Number(value) || 0) / maximum) * 100));
};

// 通过事件委托捕获 v-html 中的图片 ID；rebuild 无 /api/image-evidence 兜底，
// 只从消息自带的 images 列表里按 image_id 匹配（预签名 URL 可直接展示）。
export const resolveMarkdownImage = (event, message) => {
  const link = event.target?.closest?.(".markdown-image-id[data-image-id]");
  if (!link) return null;
  event.preventDefault();
  const imageId = link.getAttribute("data-image-id");
  const image = (message.images || []).find((item) => String(item.image_id || "") === imageId);
  return image ? { ...image, image_id: imageId } : { image_id: imageId, url: "" };
};
'''
(base / 'src/components/chat/chatRendering.js').write_text(chat_rendering, encoding='utf-8')
print('chatRendering.js OK')

# ---------- 4) ChatMessages.vue：删减版，去掉报告/操作栏/版本 ----------
chat_messages = '''<template>
  <div v-if="!messages.length" class="message assistant">
    <div class="bubble answer">
      <div class="markdown-body"><p>我是你的气象灾害问答助手，请问你有什么想咨询的吗？</p></div>
    </div>
  </div>

  <div
    v-for="message in messages"
    :key="message.local_id || message.message_id"
    class="message"
    :class="message.role"
  >
    <div class="bubble" :class="{ answer: message.role === 'assistant' }">
      <ProcessingStatus v-if="isProcessingMessage(message)" :progress="message.progress" />
      <template v-if="showTextContent(message)">
        <div
          v-if="message.role === 'assistant'"
          class="markdown-body"
          v-html="renderMarkdown(message.content)"
          @click="openMarkdownImage($event, message)"
        />
        <span v-else class="user-text">{{ message.content }}</span>
      </template>

      <SmartCaseResult
        v-if="
          message.role === 'assistant' &&
          message.agent_type === 'smart_case_match' &&
          message.agent_result?.matched_cases
        "
        :result="message.agent_result"
      />

      <div v-if="message.role === 'assistant' && message.visuals?.length" class="answer-visuals">
        <section
          v-for="visual in message.visuals"
          :key="visual.title || JSON.stringify(visual)"
          class="answer-visual"
        >
          <p class="visual-title">{{ visual.title }}</p>
          <div v-if="visual.type === 'bar'" class="bar-chart">
            <div v-for="item in visual.items || []" :key="item.label" class="bar-row">
              <span class="bar-label">{{ item.label }}</span>
              <div class="bar-track">
                <span
                  class="bar-fill"
                  :style="{ width: `${barPercent(item.value, visual.items)}%` }"
                />
              </div>
              <span class="bar-value">{{ item.value }}</span>
            </div>
          </div>
          <div v-else-if="visual.type === 'table'" class="visual-table-wrap">
            <table class="visual-table">
              <thead>
                <tr>
                  <th v-for="column in visual.columns || []" :key="column.key">
                    {{ column.label }}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(row, rowIndex) in visual.rows || []" :key="rowIndex">
                  <td v-for="column in visual.columns || []" :key="column.key">
                    {{ row[column.key] }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  </div>
</template>

<script setup>
import SmartCaseResult from "../SmartCaseResult.vue";
import ProcessingStatus from "../ProcessingStatus.vue";
import "../../styles/answer-content.css";
import {
  barPercent,
  isProcessingMessage,
  renderMarkdown,
  resolveMarkdownImage,
  showTextContent,
} from "./chatRendering";

defineProps({
  messages: {
    type: Array,
    default: () => [],
  },
});

const emit = defineEmits(["preview-image"]);

const openMarkdownImage = (event, message) => {
  const image = resolveMarkdownImage(event, message);
  if (image?.url) emit("preview-image", image);
};
</script>

<style scoped>
.message {
  display: flex;
  margin-bottom: 28px;
  width: 100%;
}

.message.user {
  justify-content: flex-end;
}

.bubble {
  color: #262624;
  font-size: 15px;
  line-height: 1.72;
  max-width: min(680px, 82%);
  overflow-wrap: anywhere;
}

.message.user .bubble {
  background: #eeeeec;
  border: 1px solid #e8e8e5;
  border-radius: 16px;
  color: #242422;
  padding: 9px 14px;
}

.message.assistant .bubble {
  max-width: 100%;
  width: 100%;
}

.user-text {
  white-space: pre-wrap;
}

.answer-visuals {
  border-top: 1px solid #e4e4e0;
  margin-top: 18px;
  padding-top: 16px;
}

.answer-visuals {
  display: grid;
  gap: 12px;
}

.answer-visual {
  background: #ffffff;
  border: 1px solid #deded9;
  border-radius: 7px;
  display: grid;
  gap: 10px;
  overflow: hidden;
  padding: 10px;
}

.visual-title {
  font-size: 13px;
  font-weight: 650;
  margin: 0;
}

.bar-chart {
  display: grid;
  gap: 8px;
}

.bar-row {
  align-items: center;
  display: grid;
  gap: 8px;
  grid-template-columns: 70px minmax(0, 1fr) 42px;
}

.bar-label,
.bar-value {
  color: #656560;
  font-size: 12px;
}

.bar-value {
  text-align: right;
}

.bar-track {
  background: #e9e9e5;
  border-radius: 4px;
  height: 10px;
  overflow: hidden;
}

.bar-fill {
  background: #3c806b;
  display: block;
  height: 100%;
}

.visual-table-wrap {
  overflow: auto;
}

.visual-table {
  border-collapse: separate;
  border-spacing: 0;
  border: 1px solid #d8d8d3;
  border-radius: 7px;
  overflow: hidden;
  min-width: 100%;
  white-space: normal;
}

.visual-table th,
.visual-table td {
  border-bottom: 1px solid #e2e2de;
  color: #343431;
  font-size: 13px;
  line-height: 1.5;
  padding: 7px 8px;
  text-align: left;
  vertical-align: top;
}

.visual-table th {
  background: #343432;
  color: #ffffff;
  font-weight: 650;
}

.visual-table tbody tr:nth-child(even) {
  background: #f3f3f0;
}

/* 可点击图片 ID 保留原有代码样式，并用蓝色下划线提示可点击。 */
.markdown-body :deep(.markdown-image-id) {
  color: inherit;
  cursor: pointer;
  text-decoration: underline;
  text-decoration-color: #1677ff;
  text-underline-offset: 3px;
}

.markdown-body :deep(.markdown-image-id:focus-visible) {
  outline: 2px solid #3c806b;
  outline-offset: 2px;
}

@media (max-width: 760px) {
  .bubble {
    font-size: 14px;
    max-width: 90%;
  }

  .message.assistant .bubble {
    max-width: 100%;
  }
}
</style>
'''
(base / 'src/components/chat/ChatMessages.vue').write_text(chat_messages, encoding='utf-8')
print('ChatMessages.vue OK')
