<template>
  <!-- 首屏加载中 -->
  <div v-if="loading" class="dash-loading">
    <span class="boot-weather" aria-hidden="true">🌦️</span>
    <p>数据加载中…</p>
  </div>

  <!-- 首屏加载失败 -->
  <div v-else-if="errorMsg" class="dash-error">
    <span class="boot-weather" aria-hidden="true">🌦️</span>
    <p>{{ errorMsg }}</p>
    <button @click="loadAll">重新加载</button>
  </div>

  <!-- 主页主体 -->
  <div v-else class="page dash-page">
    <header class="banner">
      <div class="brand">
        <div class="emblem">⛈️</div>
        <div>
          <h1>山西省气象灾害综合分析平台</h1>
          <div class="en">SHANXI METEOROLOGICAL DISASTER ANALYSIS PLATFORM</div>
        </div>
      </div>
      <div class="nav">
        <a :class="{ on: activeTab === 'overview' }" @click="activeTab = 'overview'">综合总览</a>
        <a :class="{ on: activeTab === 'region' }" @click="activeTab = 'region'">区域与灾种</a>
        <a :class="{ on: activeTab === 'warning' }" @click="activeTab = 'warning'">预警反馈</a>
        <a :class="{ on: activeTab === 'timeline' }" @click="activeTab = 'timeline'">过程时间轴</a>
        <a :class="{ on: activeTab === 'gallery' }" @click="activeTab = 'gallery'">图件画廊</a>
        <router-link class="nav-chat-link" to="/">聊天问答</router-link>
      </div>
      <div class="tools">
        <div class="month-pick">
          月份
          <select v-model="currentMonth" @change="handleMonthChange">
            <option v-for="m in monthOptions" :key="m" :value="m">{{ monthLabel(m) }}</option>
          </select>
        </div>
        <button class="btn-export" :disabled="exporting" @click="handleExportReport">
          {{ exporting ? '月报生成中…' : '📄 导出月报 PDF' }}
        </button>
      </div>
    </header>

    <!-- ① 综合总览 -->
    <div class="tab-page" :class="{ active: activeTab === 'overview' }">
      <section>
        <div class="sec-head"><span class="tick"></span><h2>数据资产总览</h2><span class="tag">实时数据底座</span></div>
        <div class="kpi-row" ref="assetKpis"></div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>受灾区域与极值</h2><span class="tag">11 个地级市</span></div>
        <div class="grid3">
          <div class="card">
            <h3><span class="ic">🗺️</span>山西省各市受灾热度（2025 年被点名过程数）</h3>
            <div class="map-wrap" ref="mapBox"></div>
            <div class="map-legend"><span>✦ 星点大小 = 被点名过程数</span><span>✦ 颜色：青 → 紫（热度递增）· 真实行政区划</span></div>
          </div>
          <div class="card"><h3><span class="ic">🏆</span>2025 年气象极值榜单</h3><div ref="extremeBox"></div></div>
        </div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>过程与灾种分析</h2><span class="tag">{{ assets.processes }} 个天气过程</span></div>
        <div class="row3">
          <div class="card"><h3><span class="ic">📅</span>月度过程数量</h3><div class="bars" ref="mcBar"></div></div>
          <div class="card"><h3><span class="ic">🌪️</span>灾种分布（TOP8）</h3><div class="hlist" ref="disList"></div></div>
          <div class="card"><h3><span class="ic">📈</span>预警命中率趋势</h3><div class="line-wrap"><svg class="line" ref="rateLine" viewBox="0 0 400 190"></svg></div></div>
        </div>
      </section>
    </div>

    <!-- ② 区域与灾种 -->
    <div class="tab-page" :class="{ active: activeTab === 'region' }">
      <section>
        <div class="sec-head"><span class="tick"></span><h2>灾种 × 城市 关联分析</h2><span class="tag">涉及过程数</span></div>
        <div class="card"><div class="heat" ref="dmMatrix"></div></div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>各市受灾热度排行</h2><span class="tag">被点名过程数</span></div>
        <div class="card"><div class="hlist" ref="cityList"></div></div>
      </section>
    </div>

    <!-- ③ 预警反馈 -->
    <div class="tab-page" :class="{ active: activeTab === 'warning' }">
      <section>
        <div class="sec-head"><span class="tick"></span><h2>月度预警反馈汇总</h2><span class="tag">{{ monthLabelText }}</span></div>
        <div class="card">
          <div class="fb-row" ref="fbKpis"></div>
        </div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>市 × 逐日 预警/实况 对照</h2><span class="tag">{{ monthLabelText }}</span></div>
        <div class="card">
          <div class="heat" ref="heatBox"></div>
          <div class="map-legend" ref="heatLegend" style="margin-top:10px"></div>
        </div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>预警反馈 · 前中后对比</h2><span class="tag">{{ monthLabelText }}</span></div>
        <div ref="fbList"></div>
      </section>
    </div>

    <!-- ④ 过程时间轴 -->
    <div class="tab-page" :class="{ active: activeTab === 'timeline' }">
      <section>
        <div class="sec-head"><span class="tick"></span><h2>过程时间轴</h2><span class="tag">{{ timelineRange }} · 甘特图</span></div>
        <div class="card"><div class="timeline"><svg class="gantt" ref="gantt" viewBox="0 0 1120 400"></svg></div></div>
      </section>
      <section>
        <div class="sec-head"><span class="tick"></span><h2>过程清单</h2><span class="tag">{{ assets.processes }} 个天气过程</span></div>
        <div class="card"><div class="heat" ref="caseList"></div></div>
      </section>
    </div>

    <!-- ⑤ 图件画廊 -->
    <div class="tab-page" :class="{ active: activeTab === 'gallery' }">
      <section>
        <div class="sec-head"><span class="tick"></span><h2>过程图件画廊</h2><span class="tag">{{ assets.images }} 张入库图件（MinIO）</span></div>
        <div class="card">
          <div class="gallery" ref="galleryBox"></div>
          <div class="foot" style="margin-top:14px">展示 MinIO 预签名图件（降水实况 / 环流形势 / 积雪深度 / 降雨量预报 / 极大风速 / 雷达拼图）。</div>
        </div>
      </section>
    </div>

    <!-- ⑥ 聊天问答 -->
    <div class="tab-page" :class="{ active: activeTab === 'chat' }">
      <section>
        <div class="card placeholder">
          <div class="big">💬</div>
          <h3>气象灾害个例智能问答</h3>
          <p>自然语言提问，返回结构化证据、相似个例与图表<br>（示例：“2025年3月14-15日暴雪过程发布了哪些预警？”）</p>
          <router-link class="btn-chat" to="/">进入聊天问答界面</router-link>
        </div>
      </section>
    </div>

    <div class="foot">
      <b>数据来源：</b>2025 年 1~7 月山西省天气过程总结（case_record {{ assets.processes }} / warning {{ assets.warnings }} / image_metadata {{ assets.images }} / case_metric_value {{ assets.metrics }}）。命中/空报按“前一日预报下一日 + 发布日次日”生效窗口判定，漏报按“有实况但无预警的过程数”统计。
    </div>
  </div>
</template>

<script setup>
// 综合分析主页（DashboardView）：数据加载与 SVG/表格渲染，独立于聊天页面。
import { computed, nextTick, onMounted, ref } from "vue";
import { ElMessage } from "element-plus";
import { SHANXI_MAP } from "../assets/shanxiMap.js";
import {
  createMonthlyReport,
  downloadDashboardFile,
  fetchDashboardOverview,
  fetchExtremes,
  fetchGallery,
  fetchRegionHeat,
  fetchRegionMatrix,
  fetchTimeline,
  fetchWarningDetail,
  fetchWarningHeatmap,
  fetchWarningOverview,
  getApiErrorMessage,
} from "../api.js";

// ---------- 状态 ----------
const activeTab = ref("overview");    // 当前导航
const currentMonth = ref("2025-03");  // 预警反馈默认月份
const monthOptions = ref([]);         // 有预警发布的月份列表
const loading = ref(true);            // 首屏加载中
const errorMsg = ref("");             // 首屏错误信息
const exporting = ref(false);         // 月报 PDF 导出中

// ---------- 数据 ----------
const overviewData = ref(null); // 综合总览
const regionHeat = ref(null);   // 区域热度
const extremes = ref(null);     // 极值榜单
const regionMatrix = ref(null); // 灾种 × 城市矩阵
const timeline = ref(null);     // 过程时间轴
const gallery = ref(null);      // 图件画廊
const warnOverview = ref(null); // 月度预警汇总
const warnHeatmap = ref(null);  // 市 × 逐日热力图
const warnDetail = ref(null);   // 前中后对比明细

// ---------- 渲染容器（模板 ref） ----------
const assetKpis = ref(null);
const mapBox = ref(null);
const extremeBox = ref(null);
const mcBar = ref(null);
const disList = ref(null);
const rateLine = ref(null);
const dmMatrix = ref(null);
const cityList = ref(null);
const fbKpis = ref(null);
const heatBox = ref(null);
const heatLegend = ref(null);
const fbList = ref(null);
const gantt = ref(null);
const caseList = ref(null);
const galleryBox = ref(null);

// 资产 KPI 派生对象（模板中使用）。
const assets = computed(() => overviewData.value?.assets || {});

// 预警反馈页月份标签，如 “2025年3月”。
const monthLabelText = computed(() => {
  const m = currentMonth.value;
  return m ? m.slice(0, 4) + "年" + Number(m.slice(5)) + "月" : "";
});

// 时间轴月份范围标签，如 “2025 年 1~7 月”。
const timelineRange = computed(() => {
  const cases = timeline.value?.cases || [];
  if (!cases.length) return "2025";
  const first = cases[0].start.slice(0, 7);
  const lastSource = cases[cases.length - 1].end || cases[cases.length - 1].start;
  const last = lastSource.slice(0, 7);
  return first.slice(0, 4) + " 年 " + Number(first.slice(5)) + "~" + Number(last.slice(5)) + " 月";
});

// 月份下拉文案，如 “3月（2025）”。
const monthLabel = (m) => `${Number(m.slice(5))}月（${m.slice(0, 4)}）`;

onMounted(loadAll);

// ---------- 首屏加载 ----------
async function loadAll() {
  loading.value = true;
  errorMsg.value = "";
  try {
    const [ov, rh, ex, rm, tl, gl] = await Promise.all([
      fetchDashboardOverview(),
      fetchRegionHeat(),
      fetchExtremes(),
      fetchRegionMatrix(),
      fetchTimeline(),
      fetchGallery(null, 500),
    ]);
    overviewData.value = ov;
    regionHeat.value = rh;
    extremes.value = ex;
    regionMatrix.value = rm;
    timeline.value = tl;
    gallery.value = gl;
    // 月份下拉取“有预警发布的月份”（命中率趋势），默认 2025-03。
    const trend = ov.trend || [];
    monthOptions.value = trend.map((t) => t.month);
    if (monthOptions.value.length && !monthOptions.value.includes("2025-03")) {
      currentMonth.value = monthOptions.value[0];
    }
    // 先结束加载态并等待主内容渲染完成，模板 ref 才会可用。
    loading.value = false;
    await nextTick();
    renderOverview();
    renderRegion();
    renderTimeline();
    renderGallery();
    await loadWarning(currentMonth.value);
  } catch (error) {
    errorMsg.value = getApiErrorMessage(error, "数据加载失败");
  } finally {
    loading.value = false;
  }
}

const handleMonthChange = () => loadWarning(currentMonth.value);

// ---------- ① 综合总览 ----------
function renderOverview() {
  const assetsNow = assets.value;
  const mc = overviewData.value.monthly_cases || [];
  const dis = overviewData.value.disasters || [];
  const trend = overviewData.value.trend || [];
  const mcMonths = mc.map((x) => x.month).filter(Boolean);
  const first = mcMonths[0] || "";
  const last = mcMonths[mcMonths.length - 1] || "";
  const range = first && last ? first.slice(0, 4) + "年" + Number(first.slice(5)) + "~" + Number(last.slice(5)) + "月" : "2025年1~7月";
  // KPI 卡片
  const kpis = [
    { c: "#38bdf8", lbl: "天气过程", num: assetsNow.processes ?? 0, unit: "个", sub: range },
    { c: "#34d399", lbl: "预警发布", num: assetsNow.warnings ?? 0, unit: "期", sub: "覆盖全部月份" },
    { c: "#a78bfa", lbl: "入库图件", num: assetsNow.images ?? 0, unit: "张", sub: "实况/环流/预报图" },
    { c: "#fbbf24", lbl: "结构化指标", num: assetsNow.metrics ?? 0, unit: "条", sub: "风速/降水/温度" },
    { c: "#f472b6", lbl: "覆盖月份", num: assetsNow.months ?? 0, unit: "月", sub: range },
    { c: "#22d3ee", lbl: "覆盖地市", num: assetsNow.cities ?? 0, unit: "市", sub: "山西省全境" },
  ];
  assetKpis.value.innerHTML = kpis
    .map((k) => `<div class="card kpi" style="--c:${k.c}"><div class="grow"></div><div class="lbl">${k.lbl}</div><div class="num">${k.num}<small>${k.unit}</small></div><div class="sub">${k.sub}</div></div>`)
    .join("");
  // 地图
  renderMap();
  // 极值榜单
  const groups = extremes.value?.groups || [];
  const groupColors = ["#38bdf8", "#a78bfa", "#fbbf24", "#34d399"];
  extremeBox.value.innerHTML = groups
    .map((ex, gi) => {
      const c = groupColors[gi] || "#38bdf8";
      const items = (ex.items || [])
        .map((it) => `<div class="ex-row"><span class="loc">${it.location || "—"}</span><span class="dt">${it.occurred_on || ""}</span><span class="v">${it.value}${ex.unit}</span></div>`)
        .join("");
      return `<div class="ex-group"><div class="ttl"><span class="dot" style="background:${c};color:${c}"></span>${ex.name}（${ex.unit}）</div>${items}</div>`;
    })
    .join("");
  // 月度过程柱状图
  const mcEntries = mc.map((x) => [x.month.slice(5), x.count]);
  const mcMax = Math.max(...mcEntries.map(([, v]) => v), 1);
  mcBar.value.innerHTML = mcEntries
    .map(([m, v]) => {
      const h = Math.round((v / mcMax) * 135);
      return `<div class="bar-col"><div class="bar-val">${v}</div><div style="display:flex;align-items:flex-end;height:135px"><div class="bar-stack" style="height:${h}px"></div></div><div class="bar-m">${m}月</div></div>`;
    })
    .join("");
  // 灾种分布 TOP8
  const disMax = Math.max(...dis.map((d) => d.count), 1);
  const colors = ["#38bdf8", "#22d3ee", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#60a5fa"];
  disList.value.innerHTML = dis
    .map((d, i) => {
      const w = Math.round((d.count / disMax) * 100);
      const c = colors[i % colors.length];
      return `<div class="hrow"><span class="nm">${d.name}</span><div class="track"><div class="fill" style="width:${w}%;background:linear-gradient(90deg,${c}88,${c});box-shadow:0 0 8px ${c}66"></div></div><span class="val">${d.count}</span></div>`;
    })
    .join("");
  // 命中率趋势折线
  renderTrendLine(trend);
}

// 地图：真实山西 11 市 SVG 边界 + 热度渐变 + 星点。
function renderMap() {
  const heatByName = {};
  (regionHeat.value?.cities || []).forEach((c) => {
    heatByName[c.name] = c.named_count || 0;
  });
  const cities = SHANXI_MAP.map.cities.map((c) => ({
    ...c,
    v: heatByName[c.name] ?? 0,
  }));
  const maxV = Math.max(...cities.map((c) => c.v), 1);
  const fillColor = (v) => {
    const t = maxV ? v / maxV : 0;
    return `rgba(${37 + Math.round(t * 70)}, ${99 + Math.round(t * 60)}, ${235 - Math.round(t * 20)}, ${0.18 + t * 0.5})`;
  };
  const starColor = (v) => {
    const t = maxV ? v / maxV : 0;
    return t > 0.7 ? "#f0abfc" : t > 0.45 ? "#a78bfa" : t > 0.25 ? "#38bdf8" : "#22d3ee";
  };
  const sparkle = (cx, cy, r) =>
    `${cx},${cy - r} ${cx + r * 0.22},${cy - r * 0.22} ${cx + r},${cy} ${cx + r * 0.22},${cy + r * 0.22} ${cx},${cy + r} ${cx - r * 0.22},${cy + r * 0.22} ${cx - r},${cy} ${cx - r * 0.22},${cy - r * 0.22}`;
  const paths = cities
    .map((c) => `<path d="${c.path}" fill="${fillColor(c.v)}" stroke="#38bdf8" stroke-width="1.1" style="filter:drop-shadow(0 0 6px rgba(56,189,248,.4))"/>`)
    .join("");
  const stars = cities
    .map((c) => {
      const col = starColor(c.v);
      return `<g>
        <circle cx="${c.cx}" cy="${c.cy}" r="${c.r + 9}" fill="${col}" opacity="0.15"/>
        <circle cx="${c.cx}" cy="${c.cy}" r="${c.r + 4}" fill="${col}" opacity="0.35" style="filter:blur(3px)"/>
        <polygon points="${sparkle(c.cx, c.cy, c.r + 2)}" fill="${col}" opacity="0.95" style="filter:drop-shadow(0 0 8px ${col})"/>
        <circle cx="${c.cx}" cy="${c.cy}" r="1.6" fill="#fff"/>
        <text x="${c.cx}" y="${c.cy - c.r - 9}" text-anchor="middle" font-size="12" fill="#eaf2ff" font-weight="700" style="filter:drop-shadow(0 0 5px rgba(2,8,30,.9))">${c.name}</text></g>`;
    })
    .join("");
  mapBox.value.innerHTML = `
    <svg class="map" viewBox="0 0 ${SHANXI_MAP.map.W} ${SHANXI_MAP.map.H}">
      <defs><linearGradient id="mx" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1d4ed8" stop-opacity=".4"/><stop offset="100%" stop-color="#0b1c3f" stop-opacity=".8"/></linearGradient>
      <radialGradient id="radar" cx="50%" cy="46%" r="55%"><stop offset="0%" stop-color="#22d3ee" stop-opacity=".14"/><stop offset="100%" stop-color="#22d3ee" stop-opacity="0"/></radialGradient></defs>
      <rect width="${SHANXI_MAP.map.W}" height="${SHANXI_MAP.map.H}" fill="url(#mx)"/><rect width="${SHANXI_MAP.map.W}" height="${SHANXI_MAP.map.H}" fill="url(#radar)"/>
      ${paths}${stars}</svg>`;
}

// 命中率趋势折线。
function renderTrendLine(trend) {
  const wm = {};
  trend.forEach((t) => {
    wm[t.month] = { rate: t.hit_rate, issued: t.issued, hit: t.hit, fa: t.false_alarm, miss: t.miss };
  });
  const ms = Object.keys(wm).sort();
  if (!ms.length) {
    rateLine.value.innerHTML = "";
    return;
  }
  const pts = ms.map((m, i) => [i * 64 + 24, 170 - (wm[m].rate / 100) * 140]);
  const linePath = pts.map((p, i) => (i ? "L" : "M") + p[0] + "," + p[1]).join(" ");
  const areaPath =
    pts.length === 1
      ? `M ${pts[0][0]},170 L ${pts[0][0]},${pts[0][1]} L ${pts[0][0]},170 Z`
      : `M ${pts[0][0]},170 ${pts.map((p) => `L ${p[0]},${p[1]}`).join(" ")} L ${pts[pts.length - 1][0]},170 Z`;
  const dots = pts
    .map(
      (p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="3.5" fill="#38bdf8" style="filter:drop-shadow(0 0 5px #38bdf8)"/>
      <text x="${p[0]}" y="${p[1] - 10}" text-anchor="middle" font-size="10" fill="#dbeafe">${wm[ms[i]].rate}%</text>
      <text x="${p[0]}" y="186" text-anchor="middle" font-size="10" fill="#8fa3c7">${ms[i].slice(5)}月</text>`
    )
    .join("");
  rateLine.value.innerHTML = `
    <defs><linearGradient id="rg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8" stop-opacity=".35"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/></linearGradient></defs>
    <line x1="24" y1="30" x2="24" y2="170" stroke="#334d80" stroke-width="1"/><line x1="24" y1="170" x2="400" y2="170" stroke="#334d80" stroke-width="1"/>
    <path d="${areaPath}" fill="url(#rg)"/><path d="${linePath}" fill="none" stroke="#38bdf8" stroke-width="2.2" style="filter:drop-shadow(0 0 6px #38bdf8)"/>${dots}`;
}

// ---------- ② 区域与灾种 ----------
function renderRegion() {
  const { disasters = [], matrix = {} } = regionMatrix.value || {};
  let html = `<table class="matrix"><thead><tr><th>市＼灾种</th>${disasters.map((t) => `<th>${t}</th>`).join("")}</tr></thead><tbody>`;
  SHANXI_MAP.cities.forEach((name) => {
    const row = matrix[name] || {};
    html += `<tr><th>${name}</th>` +
      disasters
        .map((t) => {
          const v = row[t] || 0;
          const cls = v >= 4 ? "hot" : v >= 2 ? "warm" : v >= 1 ? "cool" : "zero";
          return `<td class="${cls}">${v || ""}</td>`;
        })
        .join("") + `</tr>`;
  });
  html += "</tbody></table>";
  dmMatrix.value.innerHTML = html;

  const cs = regionHeat.value?.cities || [];
  const cMax = Math.max(...cs.map((s) => s.named_count || 0), 1);
  cityList.value.innerHTML = cs
    .map((s) => {
      const w = Math.round(((s.named_count || 0) / cMax) * 100);
      return `<div class="hrow"><span class="nm">${s.name}</span><div class="track"><div class="fill" style="width:${w}%;background:linear-gradient(90deg,#22d3ee,#6366f1);box-shadow:0 0 8px #22d3ee66"></div></div><span class="val">${s.named_count || 0}</span></div>`;
    })
    .join("");
}

// ---------- ④ 过程时间轴 ----------
function renderTimeline() {
  const cases = timeline.value?.cases || [];
  const toDate = (s) => new Date(String(s || "").slice(0, 10));
  const minStart = cases.length ? toDate(cases[0].start) : new Date();
  let maxEnd = minStart;
  cases.forEach((c) => {
    const e = toDate(c.end || c.start);
    if (e > maxEnd) maxEnd = e;
  });
  const totalDays = Math.max(1, Math.round((maxEnd - minStart) / 86400000) + 1);
  const W = 1120;
  const rowH = 30;
  const top = 30;
  const h = top + cases.length * rowH + 22;
  const scale = (W - 90) / totalDays;
  let bars = "";
  let labels = "";
  let grid = "";
  const colors = ["#38bdf8", "#22d3ee", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#fb923c", "#60a5fa"];
  cases.forEach((t, i) => {
    const y = top + i * rowH;
    const s = Math.round((toDate(t.start) - minStart) / 86400000);
    const e = Math.round((toDate(t.end || t.start) - minStart) / 86400000);
    const x = 34 + s * scale;
    const w = Math.max(3, (e - s) * scale);
    const c = colors[i % colors.length];
    bars += `<rect x="${x}" y="${y + 6}" width="${w}" height="15" rx="4" fill="${c}" opacity=".85" style="filter:drop-shadow(0 0 6px ${c}88)"/>`;
    bars += `<rect x="${x}" y="${y + 6}" width="${w}" height="2" rx="1" fill="rgba(255,255,255,.5)"/>`;
    labels += `<text x="4" y="${y + 17}" font-size="10.5" fill="#8fa3c7">${String(i + 1).padStart(2, "0")}</text>`;
    const title = t.title.length > 18 ? t.title.slice(0, 18) + "…" : t.title;
    const left = x > 240;
    const lx = left ? x - 7 : x + w + 7;
    labels += `<text x="${lx}" y="${y + 17}" font-size="10.5" fill="#c7d8f5" text-anchor="${left ? "end" : "start"}">${title}</text>`;
  });
  // 月份刻度线
  let d = new Date(minStart.getFullYear(), minStart.getMonth(), 1);
  const endMonth = new Date(maxEnd.getFullYear(), maxEnd.getMonth(), 1);
  while (d <= endMonth) {
    const x = 34 + Math.round((d - minStart) / 86400000) * scale;
    grid += `<line x1="${x}" y1="${top - 8}" x2="${x}" y2="${top + cases.length * rowH + 2}" stroke="#334d80" stroke-width="1" stroke-dasharray="3 4"/>`;
    grid += `<text x="${x + 6}" y="${top - 14}" font-size="11" font-weight="700" fill="#8fa3c7">${d.getMonth() + 1}月</text>`;
    d = new Date(d.getFullYear(), d.getMonth() + 1, 1);
  }
  const svg = gantt.value;
  svg.setAttribute("viewBox", `0 0 ${W} ${h}`);
  svg.innerHTML = grid + bars + labels;
  // 过程清单
  const rows = cases
    .map((c, i) => `<tr><td>${String(i + 1).padStart(2, "0")}</td><td>${c.title}</td><td>${c.start.slice(0, 10)} ~ ${(c.end || c.start).slice(0, 10)}</td><td>${c.disasters.join("、")}</td><td>${c.regions.join("、")}</td></tr>`)
    .join("");
  caseList.value.innerHTML = `<table class="list"><thead><tr><th>#</th><th>过程标题</th><th>起止时间</th><th>灾种</th><th>区域</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ---------- ⑤ 图件画廊 ----------
function renderGallery() {
  const items = gallery.value?.items || [];
  if (!items.length) {
    galleryBox.value.innerHTML = `<div class="g-item"><span class="ico">🖼️</span><span class="lb">暂无图件</span></div>`;
    return;
  }
  galleryBox.value.innerHTML = items
    .map((it) => {
      const cap = it.caption || it.type || it.case_title || "气象图件";
      if (it.url) {
        return `<div class="g-item"><img src="${it.url}" alt="${cap}" loading="lazy"/><span class="cap">${cap}</span></div>`;
      }
      return `<div class="g-item"><span class="ico">🖼️</span><span class="lb">${cap}</span></div>`;
    })
    .join("");
  // 图片加载失败时回退为占位样式（对象存储未启动等场景，避免破图）。
  galleryBox.value.querySelectorAll("img").forEach((img) => {
    img.addEventListener("error", () => {
      const item = img.closest(".g-item");
      if (!item) return;
      const cap = img.getAttribute("alt") || "气象图件";
      item.innerHTML = `<span class="ico">🖼️</span><span class="lb">${cap}</span>`;
    });
  });
}

// ---------- ③ 预警反馈 ----------
async function loadWarning(month) {
  try {
    const [ov, hm, dt] = await Promise.all([
      fetchWarningOverview(month),
      fetchWarningHeatmap(month),
      fetchWarningDetail(month, 1, 200),
    ]);
    warnOverview.value = ov;
    warnHeatmap.value = hm;
    warnDetail.value = dt;
    renderWarning();
  } catch (error) {
    ElMessage.error(`预警反馈加载失败：${getApiErrorMessage(error)}`);
  }
}

function renderWarning() {
  const m = currentMonth.value;
  const d = warnOverview.value || {};
  // 月度 KPI：发布/命中/空报/漏报过程/命中率。
  fbKpis.value.innerHTML = [
    { c: "#38bdf8", lbl: "发布预警", num: d.issued ?? 0, unit: "期" },
    { c: "#34d399", lbl: "命中", num: d.hit ?? 0, unit: "期" },
    { c: "#fb923c", lbl: "空报", num: d.false_alarm ?? 0, unit: "期" },
    { c: "#f472b6", lbl: "漏报过程", num: d.miss ?? 0, unit: "个" },
    { c: "#22d3ee", lbl: "命中率", num: d.hit_rate ?? 0, unit: "%" },
  ]
    .map((k) => `<div class="card kpi" style="--c:${k.c}"><div class="grow"></div><div class="lbl">${k.lbl}</div><div class="num">${k.num}<small>${k.unit}</small></div><div class="sub">${m} 月度汇总</div></div>`)
    .join("");
  // 市 × 逐日 预警/实况 对照热力图
  const hm = warnHeatmap.value || { days: [], matrix: {} };
  const days = hm.days || [];
  const daysNum = days.map((x) => x.slice(-2));
  const clsMap = { hit: "hit", partial: "phit", warning: "warn", actual: "act" };
  const symMap = { hit: "✓", partial: "◐", warning: "⚠", actual: "●" };
  let html = `<table class="heat"><thead><tr><th class="city">市＼日</th>${daysNum.map((d) => `<th class="day">${d}</th>`).join("")}</tr></thead><tbody>`;
  Object.keys(hm.matrix || {}).forEach((city) => {
    const row = hm.matrix[city] || {};
    const cells = days
      .map((d) => {
        const v = row[d] || "none";
        const cls = clsMap[v] || "none";
        const sym = symMap[v] || "";
        return `<td class="${cls}" title="${city} ${d}：${v}">${sym}</td>`;
      })
      .join("");
    html += `<tr><th class="city">${city}</th>${cells}</tr>`;
  });
  html += "</tbody></table>";
  heatBox.value.innerHTML = html;
  heatLegend.value.innerHTML = `
    <span style="color:#6ee7b7">✓ 命中：有预警且实况发生</span>
    <span style="color:#d9f99d">◐ 部分命中</span>
    <span style="color:#7dd3fc">⚠ 预警待反馈（空报候选）</span>
    <span style="color:#fdba74">● 实况（漏报候选）</span>`;
  // 前中后对比明细
  const items = warnDetail.value?.items || [];
  fbList.value.innerHTML =
    items
      .map((s) => {
        const w = s.warning || {};
        const c = s.case || null;
        const hit = s.result === "hit";
        const covered = SHANXI_MAP.cities.filter((cn) => (w.area_text || "").includes(cn));
        const caseTitle = c ? c.title : "未关联到过程";
        const caseDates = c ? c.start_date + " ~ " + c.end_date : "—";
        const caseDisasters = c && c.disasters && c.disasters.length ? c.disasters.join("、") : "—";
        const caseRegions = c && c.regions && c.regions.length ? c.regions.join("、") : "—";
        const judge = hit
          ? `预警覆盖（${covered.join("、") || w.area_text || "—"}）与实况匹配，判定为<b style="color:#6ee7b7">命中</b>。`
          : `预警发布但对应区域/时段未发生匹配灾种实况，判定为<b style="color:#fdba74">空报</b>，建议人工复核。`;
        return `
        <div class="fb-item">
          <div class="fb-head"><span class="tt">${w.warning_type || ""}${w.level || ""}</span><span class="dt">${w.issue_time || ""} · ${w.variant || "常规发布"}</span>
            <span class="badge ${hit ? "b-hit" : "b-fa"}">${hit ? "命中" : "空报"}</span></div>
          <div class="fb-body">
            <div class="fb-col"><div class="ph"><span style="width:8px;height:8px;border-radius:50%;background:#38bdf8;box-shadow:0 0 8px #38bdf8"></span>前 · 预警发布</div><p>预警区域：${w.area_text || "—"}</p></div>
            <div class="fb-col"><div class="ph"><span style="width:8px;height:8px;border-radius:50%;background:#fbbf24;box-shadow:0 0 8px #fbbf24"></span>中 · 过程实况</div><p>对应过程：${caseTitle}<br>时间：${caseDates}<br>灾种：${caseDisasters}　区域：${caseRegions}</p></div>
            <div class="fb-col"><div class="ph"><span style="width:8px;height:8px;border-radius:50%;background:${hit ? "#34d399" : "#fb923c"};box-shadow:0 0 8px ${hit ? "#34d399" : "#fb923c"}"></span>后 · 反馈判定</div><p>${judge}</p></div>
          </div>
        </div>`;
      })
      .join("") || `<div class="fb-item"><div class="fb-body"><div class="fb-col"><p>当月无预警记录。</p></div></div></div>`;
}

// ---------- 月报 PDF 导出 ----------
async function handleExportReport() {
  exporting.value = true;
  try {
    const report = await createMonthlyReport(currentMonth.value);
    const url = report.url || "/api/dashboard/monthly-report/" + report.filename;
    await downloadDashboardFile(url);
    ElMessage.success(`月报已生成：${report.title || currentMonth.value + " 月度气象预警反馈月报"}`);
  } catch (error) {
    ElMessage.error(`月报导出失败：${getApiErrorMessage(error)}`);
  } finally {
    exporting.value = false;
  }
}
</script>

<style>
/* 综合分析主页样式：全部规则限定在 .dash-page 作用域，避免影响聊天页面。 */
.dash-page{--cyan:#22d3ee; --blue:#3b82f6; --sky:#7dd3fc; --violet:#a78bfa;
  --green:#34d399; --amber:#fbbf24; --red:#f87171; --orange:#fb923c;
  --txt:#e2e8f0; --sub:#8fa3c7; --line:rgba(96,165,250,.25);}
.dash-page *{box-sizing:border-box;margin:0;padding:0}
.dash-page{font-family:"Microsoft YaHei","PingFang SC",sans-serif;color:var(--txt);
  background:
    radial-gradient(1100px 620px at 12% -8%, rgba(59,130,246,.22), transparent 60%),
    radial-gradient(900px 520px at 88% 4%, rgba(34,211,238,.14), transparent 60%),
    radial-gradient(1200px 800px at 50% 120%, rgba(99,102,241,.12), transparent 55%),
    linear-gradient(180deg,#0b1c3f 0%, #081632 45%, #071129 100%);
  min-height:100vh;}
.dash-page::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:
    linear-gradient(rgba(148,163,184,.045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(148,163,184,.045) 1px, transparent 1px);
  background-size:44px 44px;}
.dash-page.page{position:relative;z-index:1;max-width:1360px;margin:0 auto;padding:22px 24px 30px}
.dash-page /* 标题栏 */
.banner{display:flex;align-items:center;gap:18px;flex-wrap:wrap;
  background:linear-gradient(180deg, rgba(17,35,80,.72), rgba(10,22,48,.5));
  border:1px solid var(--line);border-radius:16px;padding:16px 26px;
  box-shadow:0 0 34px rgba(37,99,235,.18), inset 0 0 30px rgba(56,189,248,.05);
  position:relative;overflow:hidden;margin-bottom:20px;}
.dash-page .banner::before{content:"";position:absolute;top:0;left:0;right:0;height:1px;
  background:linear-gradient(90deg,transparent,rgba(56,189,248,.9),transparent)}
.dash-page .brand{display:flex;align-items:center;gap:14px}
.dash-page .brand .emblem{width:46px;height:46px;border-radius:12px;position:relative;flex:none;
  background:radial-gradient(circle at 30% 25%, rgba(125,211,252,.9), rgba(37,99,235,.75));
  box-shadow:0 0 22px rgba(56,189,248,.55);display:flex;align-items:center;justify-content:center;font-size:24px}
.dash-page .brand h1{font-size:23px;letter-spacing:3px;font-weight:800;
  background:linear-gradient(90deg,#e0f2fe 0%,#7dd3fc 45%,#a5b4fc 100%);
  -webkit-background-clip:text;background-clip:text;color:transparent;
  text-shadow:0 0 18px rgba(125,211,252,.25)}
.dash-page .brand .en{font-size:11px;color:var(--sub);letter-spacing:4px;margin-top:3px}
.dash-page .banner .mid{flex:1;text-align:center}
.dash-page .banner .mid .deco{display:inline-flex;align-items:center;gap:10px;color:var(--sub);font-size:12px;letter-spacing:2px}
.dash-page .banner .mid .deco::before, .dash-page .banner .mid .deco::after{content:"";width:70px;height:1px;background:linear-gradient(90deg,transparent,#38bdf8)}
.dash-page .banner .mid .deco::after{background:linear-gradient(90deg,#38bdf8,transparent)}
.dash-page .nav{display:flex;gap:6px;background:rgba(15,32,70,.6);padding:4px;border-radius:10px;border:1px solid var(--line)}
.dash-page .nav a{padding:7px 15px;border-radius:8px;color:var(--sub);text-decoration:none;font-size:13px;font-weight:600}
.dash-page .nav a.on{color:#0b1c3f;background:linear-gradient(90deg,#7dd3fc,#38bdf8);box-shadow:0 0 14px rgba(56,189,248,.5)}
.dash-page .month-pick{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--sub)}
.dash-page .month-pick select{background:rgba(15,32,70,.7);color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:6px 10px;font-size:13px}
.dash-page /* 区块与卡片 */
section{margin-bottom:20px}
.dash-page .sec-head{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.dash-page .sec-head .tick{width:4px;height:16px;border-radius:2px;background:linear-gradient(180deg,#38bdf8,#6366f1);box-shadow:0 0 10px rgba(56,189,248,.8)}
.dash-page .sec-head h2{font-size:16px;letter-spacing:1px;font-weight:700;color:#eaf2ff}
.dash-page .sec-head .tag{font-size:12px;color:var(--sub);background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.25);padding:2px 10px;border-radius:999px}
.dash-page .card{background:linear-gradient(165deg, rgba(28,52,104,.5), rgba(12,26,58,.6));
  border:1px solid var(--line);border-radius:14px;padding:16px 18px;position:relative;overflow:hidden;
  box-shadow:0 0 22px rgba(37,99,235,.12), inset 0 0 26px rgba(37,99,235,.06);}
.dash-page .card::before{content:"";position:absolute;top:0;left:16px;right:16px;height:1px;
  background:linear-gradient(90deg,transparent,rgba(56,189,248,.75),transparent)}
.dash-page .card h3{font-size:13px;color:#b6cdf5;font-weight:600;margin-bottom:12px;letter-spacing:.5px}
.dash-page .card h3 .ic{margin-right:6px}
.dash-page /* KPI */
.kpi-row{display:grid;grid-template-columns:repeat(6,1fr);gap:14px}
.dash-page .kpi{padding:16px 14px;text-align:center;position:relative}
.dash-page .kpi .grow{position:absolute;left:14px;right:14px;bottom:0;height:2px;border-radius:2px;
  background:linear-gradient(90deg,transparent,var(--c,#38bdf8),transparent);box-shadow:0 0 12px var(--c,#38bdf8)}
.dash-page .kpi .lbl{font-size:12px;color:var(--sub);margin-bottom:10px;letter-spacing:1px}
.dash-page .kpi .num{font-size:32px;font-weight:800;line-height:1;color:#eef7ff;
  text-shadow:0 0 16px rgba(125,211,252,.55);font-variant-numeric:tabular-nums}
.dash-page .kpi .num small{font-size:14px;font-weight:700;color:#7dd3fc;margin-left:2px}
.dash-page .kpi .sub{font-size:11px;color:#6b84ad;margin-top:8px}
.dash-page /* 三栏 */
.grid3{display:grid;grid-template-columns:1.15fr 1fr;gap:16px}
.dash-page .row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:16px;margin-bottom:20px}
.dash-page .row2{display:grid;grid-template-columns:1.15fr 1fr;gap:16px;margin-bottom:20px}
.dash-page /* 地图 */
.map-wrap{position:relative}
.dash-page svg.map{height:500px;width:auto;display:block;margin:0 auto}
.dash-page .pulse{animation:none}
.dash-page .map-legend{display:flex;gap:14px;font-size:11px;color:var(--sub);margin-top:6px;flex-wrap:wrap}
.dash-page /* 极值 */
.ex-group{margin-bottom:12px}
.dash-page .ex-group:last-child{margin-bottom:0}
.dash-page .ex-group .ttl{font-size:12px;color:#9db8e8;font-weight:700;margin-bottom:6px;display:flex;align-items:center;gap:6px}
.dash-page .ex-group .ttl .dot{width:6px;height:6px;border-radius:50%;box-shadow:0 0 8px currentColor}
.dash-page .ex-row{display:flex;align-items:center;gap:8px;padding:6px 0;border-bottom:1px dashed rgba(148,163,184,.14);font-size:12.5px}
.dash-page .ex-row:last-child{border-bottom:none}
.dash-page .ex-row .loc{color:#c7d8f5;flex:1}
.dash-page .ex-row .dt{color:#6b84ad;font-size:11px}
.dash-page .ex-row .v{font-weight:800;color:#e0f2fe;text-shadow:0 0 10px rgba(125,211,252,.5);font-variant-numeric:tabular-nums}
.dash-page /* 柱状 */
.bars{display:flex;align-items:flex-end;gap:14px;height:170px;padding:4px 6px 0}
.dash-page .bar-col{flex:1;display:flex;flex-direction:column;align-items:center;gap:7px;height:100%;justify-content:flex-end}
.dash-page .bar-val{font-size:12px;font-weight:700;color:#dbeafe;text-shadow:0 0 8px rgba(125,211,252,.6)}
.dash-page .bar-stack{width:30px;border-radius:5px 5px 0 0;position:relative;
  background:linear-gradient(180deg,#7dd3fc,#2563eb);box-shadow:0 0 12px rgba(56,189,248,.45)}
.dash-page .bar-stack::after{content:"";position:absolute;top:0;left:4px;right:4px;height:2px;border-radius:2px;background:rgba(255,255,255,.55)}
.dash-page .bar-m{font-size:11px;color:#8fa3c7}
.dash-page /* 横向条 */
.hlist{display:flex;flex-direction:column;gap:9px}
.dash-page .hrow{display:grid;grid-template-columns:64px 1fr 26px;gap:9px;align-items:center;font-size:12px}
.dash-page .hrow .nm{color:#c7d8f5}
.dash-page .hrow .track{height:12px;border-radius:6px;background:rgba(30,60,110,.6);overflow:hidden;border:1px solid rgba(96,165,250,.15)}
.dash-page .hrow .fill{height:100%;border-radius:6px}
.dash-page .hrow .val{font-weight:700;color:#dbeafe;text-align:right;font-variant-numeric:tabular-nums}
.dash-page /* 折线 */
.line-wrap{height:170px}
.dash-page svg.line{width:100%;height:100%;overflow:visible}
.dash-page /* 矩阵 */
.heat{overflow-x:auto}
.dash-page table.matrix{border-collapse:collapse;width:100%;min-width:760px}
.dash-page .matrix th, .dash-page .matrix td{border:1px solid rgba(96,165,250,.16);font-size:11px;text-align:center;padding:6px 4px}
.dash-page .matrix thead th{background:rgba(37,99,235,.16);color:#c7d8f5;font-weight:600}
.dash-page .matrix tbody th{background:rgba(30,58,110,.35);color:#dbeafe;font-weight:600;text-align:left;padding-left:10px}
.dash-page .matrix td.hot{background:rgba(56,189,248,.5);color:#f0fbff;font-weight:800;text-shadow:0 0 8px rgba(125,211,252,.7)}
.dash-page .matrix td.warm{background:rgba(59,130,246,.32);color:#dbeafe;font-weight:700}
.dash-page .matrix td.cool{background:rgba(59,130,246,.14);color:#9db8e8}
.dash-page .matrix td.zero{background:transparent;color:#3d5478}
.dash-page /* 甘特 */
.timeline{overflow-x:auto}
.dash-page svg.gantt{width:100%;min-width:1040px}
.dash-page /* 预警反馈 KPI */
.fb-row{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:14px}
.dash-page /* 画廊 */
.gallery{display:grid;grid-template-columns:repeat(6,1fr);gap:14px}
.dash-page .g-item{aspect-ratio:4/3;border-radius:12px;position:relative;overflow:hidden;
  background:radial-gradient(circle at 30% 20%, rgba(59,130,246,.35), rgba(12,26,58,.7));
  border:1px solid rgba(96,165,250,.3);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;
  box-shadow:inset 0 0 22px rgba(37,99,235,.15)}
.dash-page .g-item .ico{font-size:26px;filter:drop-shadow(0 0 8px rgba(125,211,252,.6))}
.dash-page .g-item .lb{font-size:12px;color:#c7d8f5;font-weight:600}
.dash-page .g-item::after{content:"";position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,rgba(125,211,252,.8),transparent)}
.dash-page /* 说明条 */
.foot{margin-top:6px;font-size:12px;color:#60779e;line-height:1.8;
  border-top:1px dashed rgba(96,165,250,.2);padding-top:12px}
.dash-page .foot b{color:#9db8e8}
.dash-page .tab-page{display:none}
.dash-page .tab-page.active{display:block;animation:fadeIn .25s ease}
.dash-page .nav a{cursor:pointer}
.dash-page table.heat{border-collapse:collapse;width:100%;min-width:860px}
.dash-page .heat th, .dash-page .heat td{border:1px solid rgba(96,165,250,.15);font-size:10.5px;text-align:center;padding:4px 0;min-width:20px}
.dash-page .heat th.city{position:sticky;left:0;background:#0d2148;color:#dbeafe;font-weight:700;text-align:left;padding-left:10px;min-width:66px}
.dash-page .heat th.day{background:#102b5e;color:#8fa3c7;font-weight:600}
.dash-page .hit{background:rgba(52,211,153,.5);color:#d1fae5;font-weight:700;text-shadow:0 0 8px rgba(52,211,153,.6)}
.dash-page .phit{background:rgba(190,242,100,.3);color:#ecfccb}
.dash-page .warn{background:rgba(56,189,248,.42);color:#e0f2fe;font-weight:600}
.dash-page .act{background:rgba(251,146,60,.34);color:#ffedd5}
.dash-page .none{color:#2c4570}
.dash-page .fb-item{border:1px solid var(--line);border-radius:14px;overflow:hidden;margin-bottom:14px;
  background:linear-gradient(165deg, rgba(28,52,104,.42), rgba(12,26,58,.55))}
.dash-page .fb-head{display:flex;align-items:center;gap:12px;padding:12px 18px;background:rgba(15,32,70,.6);border-bottom:1px solid rgba(96,165,250,.2);flex-wrap:wrap}
.dash-page .fb-head .tt{font-weight:700;color:#eaf2ff}
.dash-page .fb-head .dt{font-size:12px;color:#8fa3c7}
.dash-page .fb-body{display:grid;grid-template-columns:1fr 1fr 1fr}
.dash-page .fb-col{padding:14px 18px;border-right:1px solid rgba(96,165,250,.14)}
.dash-page .fb-col:last-child{border-right:none}
.dash-page .fb-col .ph{font-size:12px;font-weight:700;margin-bottom:8px;display:flex;align-items:center;gap:6px;color:#dbeafe}
.dash-page .fb-col p{font-size:12.5px;color:#b6cdf5;line-height:1.7}
.dash-page .badge{padding:2px 12px;border-radius:999px;font-size:12px;font-weight:700}
.dash-page .b-hit{background:rgba(52,211,153,.18);color:#6ee7b7;border:1px solid rgba(52,211,153,.4)}
.dash-page .b-fa{background:rgba(251,146,60,.16);color:#fdba74;border:1px solid rgba(251,146,60,.4)}
.dash-page table.list{border-collapse:collapse;width:100%}
.dash-page .list th, .dash-page .list td{border:1px solid rgba(96,165,250,.15);font-size:12px;padding:7px 10px}
.dash-page .list thead th{background:rgba(37,99,235,.16);color:#c7d8f5;text-align:left;font-weight:600}
.dash-page .list tbody td{color:#c7d8f5}
.dash-page .list tbody tr:nth-child(even){background:rgba(30,58,110,.18)}
.dash-page .placeholder{display:flex;flex-direction:column;align-items:center;justify-content:center;padding:90px 20px;gap:16px;color:#8fa3c7;text-align:center}
.dash-page .placeholder .big{font-size:56px;filter:drop-shadow(0 0 16px rgba(125,211,252,.5))}
.dash-page .placeholder h3{font-size:20px;color:#dbeafe;letter-spacing:2px}
.dash-page .placeholder p{font-size:13px;line-height:1.9}
@keyframes fadeIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}

/* ---- DashboardView 新增：图件真实图片 / 导出按钮 / 聊天入口 / 加载态 ---- */
.dash-page .g-item img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.dash-page .g-item .cap{position:absolute;left:0;right:0;bottom:0;background:rgba(2,8,30,.6);color:#c7d8f5;font-size:11px;padding:5px 8px;text-align:left;text-overflow:ellipsis;white-space:nowrap;overflow:hidden}
.dash-page .banner .tools{display:flex;align-items:center;gap:10px}
.dash-page .btn-export{display:inline-flex;align-items:center;gap:6px;background:linear-gradient(90deg,#38bdf8,#6366f1);color:#081632;font-size:13px;font-weight:700;border:none;border-radius:8px;padding:7px 14px;cursor:pointer;box-shadow:0 0 14px rgba(56,189,248,.4)}
.dash-page .btn-export:hover{filter:brightness(1.12)}
.dash-page .btn-export:disabled{opacity:.6;cursor:not-allowed}
.dash-page .nav a.nav-chat-link{color:#7dd3fc}
.dash-page .btn-chat{display:inline-block;margin-top:10px;padding:10px 26px;border-radius:10px;background:linear-gradient(90deg,#7dd3fc,#38bdf8);color:#0b1c3f;font-weight:700;font-size:14px;text-decoration:none;box-shadow:0 0 18px rgba(56,189,248,.5)}
.dash-loading,.dash-error{min-height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;color:#8fa3c7;background:linear-gradient(180deg,#0b1c3f 0%,#081632 45%,#071129 100%);font-family:"Microsoft YaHei","PingFang SC",sans-serif}
.dash-loading .boot-weather{font-size:40px;filter:drop-shadow(0 0 16px rgba(125,211,252,.5))}
.dash-error button{margin-top:8px;padding:8px 22px;border-radius:8px;border:none;background:linear-gradient(90deg,#7dd3fc,#38bdf8);color:#0b1c3f;font-weight:700;cursor:pointer}

.dash-page .fb-row{grid-template-columns:repeat(5,1fr)}
</style>
