<template>
  <div class="admin-page">
    <!-- 监控降级提示：Prometheus/Alertmanager 不可达或部分查询失败时友好提示 -->
    <el-alert
      v-if="summary.degraded"
      class="mb16"
      title="监控数据降级"
      type="warning"
      :closable="false"
      show-icon
      description="Prometheus / Alertmanager 当前不可达或部分指标查询失败，对应卡片显示「—」。请确认监控容器运行正常后刷新。"
    />

    <!-- 指标摘要卡片 -->
    <div class="kpi-grid">
      <div v-for="card in cards" :key="card.key" class="kpi-card">
        <div class="kpi-label">{{ card.label }}</div>
        <div class="kpi-value" :class="{ muted: card.display === '—' }">{{ card.display }}</div>
        <div class="kpi-desc">{{ card.desc }}</div>
      </div>
    </div>

    <!-- 快捷入口 -->
    <el-card class="mb16">
      <template #header>快捷入口</template>
      <div class="quick-grid">
        <router-link
          v-for="entry in quickEntries"
          :key="entry.path"
          :to="entry.path"
          class="quick-item"
        >
          <span class="quick-ic" aria-hidden="true">{{ entry.icon }}</span>
          <span>{{ entry.title }}</span>
        </router-link>
      </div>
    </el-card>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from "vue";
import { ElMessage } from "element-plus";
import { fetchAdminMetricsSummary } from "../../api";

// 指标摘要数据（items 里字段可能为 null：无样本或查询失败）。
const summary = ref({ items: {}, degraded: false, updated_at: "" });
const loading = ref(false);

// 数值格式化：null/NaN 显示「—」，否则按指定位数保留小数。
const fmtNum = (value, digits = 2) => {
  const num = Number(value);
  if (value === null || value === undefined || Number.isNaN(num)) return "—";
  return num.toFixed(digits);
};

// 延迟格式化：秒 → 毫秒（p95/p99）。
const fmtMs = (value) => {
  const num = Number(value);
  if (value === null || value === undefined || Number.isNaN(num)) return "—";
  return `${(num * 1000).toFixed(1)} ms`;
};

// Token 总量格式化：<1K 原样，否则 K/M 缩写。
const fmtTokens = (value) => {
  const num = Number(value);
  if (value === null || value === undefined || Number.isNaN(num)) return "—";
  if (num >= 1e6) return `${(num / 1e6).toFixed(2)}M`;
  if (num >= 1e3) return `${(num / 1e3).toFixed(1)}K`;
  return String(Math.round(num));
};

// 比例格式化：小数 → 百分比。
const fmtPct = (value) => {
  const num = Number(value);
  if (value === null || value === undefined || Number.isNaN(num)) return "—";
  return `${(num * 100).toFixed(1)}%`;
};

// 六个指标卡片定义（label/desc 中文，display 由 computed 生成）。
const cards = computed(() => [
  { key: "qps", label: "请求速率 (QPS)", display: fmtNum(summary.value.items.qps, 3), desc: "近 5 分钟平均每秒请求数" },
  { key: "p95", label: "请求延迟 p95", display: fmtMs(summary.value.items.p95), desc: "近 5 分钟 95 分位耗时" },
  { key: "p99", label: "请求延迟 p99", display: fmtMs(summary.value.items.p99), desc: "近 5 分钟 99 分位耗时" },
  { key: "tokens", label: "24h Token 消耗", display: fmtTokens(summary.value.items.tokens_24h), desc: "近 24 小时模型 Token 总量" },
  { key: "mem", label: "记忆命中率", display: fmtPct(summary.value.items.memory_hit_rate), desc: "近 24 小时长期记忆命中占比" },
  { key: "alerts", label: "活动告警", display: summary.value.items.active_alerts ?? "—", desc: "Alertmanager 当前活动告警数" },
]);

// 快捷入口（跳转各管理子页）。
const quickEntries = [
  { path: "/admin/users", icon: "👥", title: "用户管理" },
  { path: "/admin/audit", icon: "📜", title: "审计日志" },
  { path: "/admin/memories", icon: "🧠", title: "记忆治理" },
  { path: "/admin/prompts", icon: "📝", title: "Prompt 版本" },
  { path: "/admin/evals", icon: "📈", title: "评测趋势" },
  { path: "/admin/monitor", icon: "🖥️", title: "监控看板" },
  { path: "/admin/configs", icon: "⚙️", title: "灰度配置" },
];

// 加载指标摘要；失败给出非阻塞提示（页面不崩）。
const load = async () => {
  loading.value = true;
  try {
    summary.value = (await fetchAdminMetricsSummary()) || { items: {}, degraded: false, updated_at: "" };
  } catch (error) {
    ElMessage.error(error?.message || "指标摘要加载失败");
  } finally {
    loading.value = false;
  }
};

onMounted(load);
</script>

<style scoped>
.admin-page {
  max-width: 1200px;
}

.mb16 {
  margin-bottom: 16px;
}

.kpi-grid {
  display: grid;
  gap: 14px;
  grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  margin-bottom: 16px;
}

.kpi-card {
  background: #ffffff;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
  padding: 16px;
}

.kpi-label {
  color: #909399;
  font-size: 13px;
}

.kpi-value {
  color: #303133;
  font-size: 26px;
  font-weight: 650;
  margin: 8px 0 4px;
}

.kpi-value.muted {
  color: #c0c4cc;
}

.kpi-desc {
  color: #909399;
  font-size: 12px;
}

.quick-grid {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
}

.quick-item {
  align-items: center;
  background: #f7f8fa;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
  color: #303133;
  display: flex;
  font-size: 14px;
  gap: 8px;
  padding: 14px;
  text-decoration: none;
  transition: border-color 0.2s, box-shadow 0.2s;
}

.quick-item:hover {
  border-color: #409eff;
  box-shadow: 0 2px 8px rgba(64, 158, 255, 0.15);
}

.quick-ic {
  font-size: 18px;
}
</style>