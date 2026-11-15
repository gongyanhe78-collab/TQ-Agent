# -*- coding: utf-8 -*-
import pathlib

base = pathlib.Path('frontend')

smart_case_result = '''<template>
  <section class="smart-result">
    <div v-if="queryTitle || queryValues.length || queryDetail" class="query-overview">
      <strong v-if="queryTitle">{{ queryTitle }}</strong>
      <div v-if="queryValues.length" class="query-chips">
        <span v-for="value in queryValues" :key="value">{{ value }}</span>
      </div>
      <p v-if="queryDetail" class="query-detail">{{ queryDetail }}</p>
    </div>

    <div class="case-list">
      <article v-for="item in result.matched_cases || []" :key="item.case_id" class="case-card">
        <header>
          <h3>{{ item.rank }}. {{ item.title }}</h3>
          <strong>{{ percent(item.retrieval_score) }}</strong>
        </header>
        <p class="meta">{{ [item.date_range, item.source_pdf].filter(Boolean).join(" · ") }}</p>
        <div class="tags">
          <span
            v-for="tag in [...(item.disaster_types || []), ...(item.affected_areas || [])]"
            :key="tag"
            >{{ tag }}</span
          >
        </div>
        <div class="scores">
          <span v-for="score in scoreItems(item)" :key="score.label"
            >{{ score.label }} {{ percent(score.value) }}</span
          >
        </div>
        <h4>匹配理由</h4>
        <InfoList :values="item.match_reasons" />
        <h4>参考经验</h4>
        <div v-if="item.key_references?.length" class="reference-list">
          <article
            v-for="(reference, referenceIndex) in item.key_references"
            :key="`${item.case_id}-reference-${referenceIndex}`"
            class="reference-item"
          >
            <p class="reference-text">
              <span class="reference-marker">{{ referenceIndex + 1 }}</span
              >{{ referenceText(reference) }}
            </p>
          </article>
        </div>
        <p v-else class="empty">暂无</p>
        <h4>关键差异</h4>
        <InfoList :values="item.key_differences" />
        <details v-if="supplementalImages(item).length" class="supplemental-evidence">
          <summary>个例其他图像资料（{{ supplementalImages(item).length }}）</summary>
          <div class="supplemental-actions">
            <figure
              v-for="image in supplementalImages(item)"
              :key="`${item.case_id}-supplemental-${image.image_id}`"
              class="supplemental-figure"
            >
              <img
                :src="assetUrl(image.url)"
                :alt="image.caption || image.image_id"
                @error="hideBrokenImage"
              />
              <figcaption>{{ image.display_no || image.caption || "图片资料" }}</figcaption>
            </figure>
          </div>
        </details>
      </article>
    </div>

    <section v-if="hasForecast" class="forecast">
      <header class="forecast-head">
        <h3>综合研判</h3>
        <span v-if="supportCaseIds.length > 1">跨个例综合</span>
      </header>
      <section v-if="hasForecastSummary" class="core-summary">
        <h4>核心结论摘要</h4>
        <p v-if="forecastSummary.similarity_assessment">
          <b>判断</b>{{ forecastSummary.similarity_assessment }}
        </p>
        <p v-for="feature in forecastSummary.core_features || []" :key="feature">
          <b>关键依据</b>{{ feature }}
        </p>
        <p v-if="forecastSummary.main_risk" class="risk">
          <b>最大风险</b>{{ forecastSummary.main_risk }}
        </p>
        <small v-if="forecastSummary.confidence !== undefined">
          摘要置信度 {{ percent(forecastSummary.confidence)
          }}<template v-if="supportCaseIds.length">
            · 支持个例 {{ supportCaseIds.join("、") }}</template
          >
        </small>
      </section>
      <ol v-if="result.forecast_tips?.length" class="forecast-tips">
        <li v-for="tip in result.forecast_tips" :key="tip.priority || tip.text">
          <p v-if="tip.focus_object"><b>关注</b>{{ tip.focus_object }}</p>
          <p v-if="tip.possible_bias"><b>偏差</b>{{ tip.possible_bias }}</p>
          <p v-if="tip.suggested_action"><b>建议</b>{{ tip.suggested_action }}</p>
          <p v-if="tip.text && !tip.focus_object">{{ tip.text }}</p>
          <small v-if="tip.confidence !== undefined"
            >{{ tip.consensus_level }} · 置信度 {{ percent(tip.confidence) }}</small
          >
        </li>
      </ol>
    </section>
  </section>
</template>

<script setup>
import { computed, defineComponent, h } from "vue";
import { API_ORIGIN } from "../api";

const props = defineProps({ result: { type: Object, required: true } });

// 查询概览：rebuild SSE 透传暂时不含 query_summary，缺失时整块隐藏（组件已 v-if 处理）。
const queryTitle = computed(() => String(props.result.query_summary?.process_name || "").trim());
const queryValues = computed(() => {
  const query = props.result.query_summary || {};
  const dateValue =
    query.date_text ||
    query.date_range ||
    [query.start_date, query.end_date].filter(Boolean).join(" 至 ");
  return [
    dateValue,
    ...(query.disaster_types || []),
    ...(query.affected_areas || []),
    ...(query.areas || []),
    ...(query.cities || []),
  ].filter(Boolean);
});
const queryDetail = computed(() => {
  const query = props.result.query_summary || {};
  return [query.observation_description, query.circulation_description, query.intensity_description]
    .filter(Boolean)
    .join("；");
});
const forecastSummary = computed(() => props.result.forecast_summary || {});
const supportCaseIds = computed(() => forecastSummary.value.support_case_ids || []);
const hasForecastSummary = computed(() =>
  Boolean(
    forecastSummary.value.similarity_assessment ||
    forecastSummary.value.main_risk ||
    forecastSummary.value.core_features?.length
  )
);
const hasForecast = computed(
  () => hasForecastSummary.value || Boolean(props.result.forecast_tips?.length)
);

// 列表项可能是纯文本，也可能包含带证据编号的结构化参考经验。
const InfoList = defineComponent({
  props: { values: { type: Array, default: () => [] } },
  setup(innerProps) {
    return () =>
      innerProps.values?.length
        ? h(
            "ul",
            { class: "info-list" },
            innerProps.values.map((value) =>
              h("li", typeof value === "object" ? value.text : value)
            )
          )
        : h("p", { class: "empty" }, "暂无");
  },
});

const percent = (value) => `${Math.round((Number(value) || 0) * 100)}%`;
const scoreItems = (item) => {
  const score = item.score_breakdown || {};
  const values = [
    { label: "综合", value: item.retrieval_score },
    { label: "落区", value: score.area },
    { label: "灾种", value: score.disaster },
    { label: "季节", value: score.temporal },
    { label: "语义", value: score.semantic },
  ];
  for (const [label, value] of Object.entries(item.metric_scores || {}))
    values.push({ label: `指标·${label}`, value });
  return values.filter((entry) => entry.value !== undefined && entry.value !== null);
};
const referenceText = (value) =>
  typeof value === "object" ? value?.text || "" : String(value || "");
const referenceImageIds = (value) =>
  typeof value === "object"
    ? (value?.evidence_image_refs || []).map((image) => String(image.image_id || ""))
    : [];

// 补充资料与主要图片证据去重，只保留没有绑定到参考经验的独立图片。
const supplementalImages = (item) => {
  const primaryIds = new Set([
    ...(item.evidence_images || []).map((image) => String(image.image_id || "")),
    ...(item.key_references || []).flatMap((reference) => referenceImageIds(reference)),
  ]);
  const seen = new Set();
  return (item.supplemental_images || []).filter((image) => {
    const imageId = String(image.image_id || "");
    if (!imageId || primaryIds.has(imageId) || seen.has(imageId)) return false;
    seen.add(imageId);
    return true;
  });
};

// rebuild 图片为对象存储预签名 URL（绝对地址原样使用），相对路径拼 API_ORIGIN。
const assetUrl = (url) => {
  if (!url || /^https?:\\/\\//i.test(url)) return url || "";
  return `${API_ORIGIN}${url.startsWith("/") ? url : `/${url}`}`;
};

// 图片资源失效时隐藏预览元素，证据按钮仍保留以便识别对应资源。
const hideBrokenImage = (event) => {
  event.currentTarget.style.display = "none";
};
</script>

<style scoped>
.smart-result {
  display: grid;
  gap: 14px;
  margin-top: 14px;
  white-space: normal;
}
.query-overview {
  border-bottom: 1px solid #deded9;
  display: grid;
  gap: 8px;
  padding-bottom: 12px;
}
.query-overview > strong {
  color: #292927;
  font-size: 14px;
  line-height: 1.55;
}
.query-chips,
.tags,
.scores {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.query-chips span,
.tags span {
  background: #edf2ef;
  border: 1px solid #ccd9d3;
  color: #365f52;
  font-size: 11px;
  padding: 3px 7px;
}
.query-detail {
  color: #656560;
  font-size: 12px;
  line-height: 1.65;
  margin: 0;
}
.case-list {
  display: grid;
  gap: 14px;
}
.case-card {
  background: #ffffff;
  border: 1px solid #deded9;
  border-radius: 7px;
  display: grid;
  gap: 10px;
  padding: 12px 14px;
}
.case-card header {
  align-items: baseline;
  display: flex;
  gap: 12px;
  justify-content: space-between;
}
.case-card h3 {
  color: #262624;
  font-size: 15px;
  line-height: 1.5;
  margin: 0;
}
.case-card header strong {
  color: #0d6172;
  flex: none;
  font-size: 13px;
}
.meta {
  color: #656560;
  font-size: 12px;
  margin: 0;
}
.scores {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.scores span {
  background: #f3f3f0;
  border-radius: 4px;
  color: #4a4a46;
  font-size: 12px;
  padding: 2px 6px;
}
.case-card h4 {
  color: #3a3a36;
  font-size: 13px;
  margin: 8px 0 0;
}
.info-list {
  display: grid;
  gap: 5px;
  list-style: none;
  margin: 5px 0 0;
  padding: 0;
}
.info-list li {
  border-left: 3px solid #cfe0d9;
  color: #454540;
  font-size: 13px;
  line-height: 1.6;
  padding: 1px 0 1px 8px;
}
.empty {
  color: #8d8d86;
  font-size: 12px;
  margin: 4px 0 0;
}
.reference-list {
  display: grid;
  gap: 8px;
  margin-top: 5px;
}
.reference-item {
  background: #f7f7f4;
  border-radius: 5px;
  padding: 8px 10px;
}
.reference-text {
  color: #43433e;
  font-size: 13px;
  line-height: 1.65;
  margin: 0;
}
.reference-marker {
  background: #3c806b;
  border-radius: 3px;
  color: #ffffff;
  display: inline-block;
  font-size: 11px;
  line-height: 1.4;
  margin-right: 7px;
  padding: 0 5px;
}
.supplemental-evidence {
  margin-top: 4px;
}
.supplemental-evidence summary {
  color: #365f52;
  cursor: pointer;
  font-size: 12px;
}
.supplemental-actions {
  display: grid;
  gap: 10px;
  margin-top: 8px;
}
.supplemental-figure {
  margin: 0;
}
.supplemental-figure img {
  border-radius: 5px;
  max-height: 260px;
  max-width: 100%;
  object-fit: contain;
}
.supplemental-figure figcaption {
  color: #656560;
  font-size: 12px;
  margin-top: 4px;
}
.forecast {
  border-top: 1px solid #deded9;
  display: grid;
  gap: 12px;
  padding-top: 14px;
}
.forecast-head {
  align-items: baseline;
  display: flex;
  gap: 10px;
  justify-content: space-between;
}
.forecast-head span {
  color: #656560;
  font-size: 12px;
}
.forecast h3 {
  font-size: 16px;
  margin: 0;
}
.forecast h4 {
  color: #3a3a36;
  font-size: 13px;
  margin: 0 0 6px;
}
.forecast p {
  margin: 5px 0;
}
.forecast b {
  color: #0d6172;
  display: inline-block;
  font-size: 11px;
  margin-right: 8px;
  min-width: 58px;
}
.core-summary {
  background: #f0f6f3;
  border-radius: 6px;
  padding: 10px 12px;
}
.core-summary .risk {
  color: #8a3d1e;
}
.core-summary small {
  color: #656560;
  display: block;
  font-size: 12px;
  margin-top: 6px;
}
.forecast-tips {
  display: grid;
  gap: 10px;
  list-style: none;
  margin: 0;
  padding: 0;
}
.forecast-tips li {
  background: #ffffff;
  border: 1px solid #deded9;
  border-radius: 6px;
  font-size: 13px;
  padding: 9px 12px;
}
.forecast-tips small {
  color: #656560;
  font-size: 12px;
}
</style>
'''
(base / 'src/components/SmartCaseResult.vue').write_text(smart_case_result, encoding='utf-8')
print('SmartCaseResult.vue OK')

# ---------- 5) vite.config.js：加 dev proxy ----------
vite_config = '''import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    host: "0.0.0.0",
    // 开发联调：/api 代理到 rebuild 后端，避免跨域。
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
'''
(base / 'vite.config.js').write_text(vite_config, encoding='utf-8')
print('vite.config.js OK')
