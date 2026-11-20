import DOMPurify from "dompurify";
import { marked } from "marked";

marked.setOptions({
  breaks: true,
  gfm: true,
});

// 图片 ID 按固定命名格式识别，不依赖当前回答附带的图片列表是否包含该资源。
const IMAGE_ID_PATTERN = /^.+-page-\d{3}-(?:snapshot|image-\d{3})$/;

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
      /(\*\*|__)?对应图片ID[:：]?(\*\*|__)?[:：]?/g,
      (_match, open = "", close = "") => `${open}对应图片${close}`
    )
    .replace(/`([^`\r\n]+)`/g, (source, rawImageId) => {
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

// 相似个例的回答：正文 markdown + 结构化小节（三段式）一起展示。
export const showTextContent = (message) => Boolean(message?.content);

// 把相似个例结构化结果（matched_cases top3 + 综合研判 + 预报提示）渲染成
// 三段式 Markdown，附加到正文之后；数据来自后端结构化字段（确定性），
// 不依赖主 Agent 文本是否完整罗列明细（方案 C1，替代原 SmartCaseResult 卡片）。
export const smartCaseSectionsMarkdown = (agentResult) => {
  const cases = agentResult?.matched_cases || [];
  if (!cases.length) return "";
  const lines = [];
  lines.push("## 历史相似个例参考");
  lines.push("");
  cases.forEach((item, index) => {
    const score = Number(item.retrieval_score || 0);
    const percent = Number.isFinite(score) ? `${(score * 100).toFixed(1)}%` : "";
    const title = item.title || "历史个例";
    lines.push(`### ${item.rank || index + 1}. ${title}${percent ? `（相似度 ${percent}）` : ""}`);
    lines.push("");
    const meta = [];
    if (item.date_range) meta.push(`发生时间：${item.date_range}`);
    if (item.disaster_types?.length) meta.push(`灾种：${item.disaster_types.join("、")}`);
    if (item.affected_areas?.length) meta.push(`影响区域：${item.affected_areas.join("、")}`);
    if (meta.length) {
      meta.forEach((line) => lines.push(`- ${line}`));
      lines.push("");
    }
    if (item.match_reasons?.length) {
      lines.push(`- 匹配理由：${item.match_reasons.join("；")}`);
      lines.push("");
    }
    if (item.key_references?.length) {
      lines.push("- 参考经验：");
      item.key_references.forEach((reference) => {
        const text = typeof reference === "string" ? reference : reference?.text || "";
        if (text) lines.push(`  - ${text}`);
      });
      lines.push("");
    }
    if (item.key_differences?.length) {
      lines.push(`- 关键差异：${item.key_differences.join("；")}`);
      lines.push("");
    }
  });
  const summary = agentResult?.forecast_summary || {};
  if (summary.similarity_assessment || summary.core_features?.length || summary.main_risk) {
    lines.push("## 综合研判");
    lines.push("");
    if (summary.similarity_assessment) lines.push(`- 判断：${summary.similarity_assessment}`);
    (summary.core_features || []).forEach((feature) => lines.push(`- 关键依据：${feature}`));
    if (summary.main_risk) lines.push(`- 最大风险：${summary.main_risk}`);
    lines.push("");
  }
  const tips = agentResult?.forecast_tips || [];
  if (tips.length) {
    lines.push("## 预报提示");
    lines.push("");
    tips.forEach((tip, index) => {
      const parts = [];
      if (tip.focus_object) parts.push(`关注 ${tip.focus_object}`);
      if (tip.suggested_action) parts.push(`建议 ${tip.suggested_action}`);
      if (tip.possible_bias) parts.push(`偏差 ${tip.possible_bias}`);
      if (tip.text) parts.push(tip.text);
      lines.push(`${index + 1}. ${parts.join("；") || tip.text || ""}`);
    });
  }
  return lines.join("\n");
};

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


// 只有已经落库且不再流式生成的回答才允许执行消息级操作（复制/反馈/分享/导出）。
export const showMessageActions = (message, sessionId) =>
  Boolean(
    sessionId &&
      message?.role === "assistant" &&
      message?.message_id &&
      message?.status === "completed"
  );

// 消息级 PDF 已经直接下载，历史 metadata 中即使保留记录也不应重新显示报告卡。
export const visibleReports = (message) =>
  (message.reports || []).filter((report) => report.report_mode !== "message_export");
