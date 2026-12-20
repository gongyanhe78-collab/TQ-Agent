<template>
  <div class="admin-page">
    <el-card class="mb16">
      <template #header>模型成本概览（近 {{ days }} 天）</template>
      <div class="filter-row">
        <el-radio-group v-model="groupBy" @change="load">
          <el-radio-button value="date">按日期</el-radio-button>
          <el-radio-button value="model">按模型</el-radio-button>
          <el-radio-button value="kind">按类型</el-radio-button>
          <el-radio-button value="agent">按 Agent</el-radio-button>
          <el-radio-button value="source">按来源</el-radio-button>
        </el-radio-group>
        <el-select v-model="days" class="days-select" @change="load">
          <el-option :value="7" label="近 7 天" />
          <el-option :value="30" label="近 30 天" />
        </el-select>
      </div>
      <div v-if="loading" class="table-loading">加载中…</div>
      <div v-else-if="error" class="table-loading error">成本数据加载失败</div>
      <template v-else>
        <div class="summary-grid">
          <div class="summary-item">
            <div class="summary-value">{{ formatTokens(summary?.total_tokens ?? 0) }}</div>
            <div class="summary-label">Token 总量</div>
          </div>
          <div class="summary-item">
            <div class="summary-value">¥{{ Number(summary?.total_cost ?? 0).toFixed(2) }}</div>
            <div class="summary-label">估算费用</div>
          </div>
          <div class="summary-item">
            <div class="summary-value">{{ summary?.call_count ?? 0 }}</div>
            <div class="summary-label">模型调用次数</div>
          </div>
        </div>
        <el-table :data="summary?.groups || []" class="cost-table" size="small">
          <el-table-column prop="key" label="维度" min-width="140" />
          <el-table-column label="Tokens" width="140" align="right">
            <template #default="{ row }">{{ formatTokens(row.tokens) }}</template>
          </el-table-column>
          <el-table-column label="估算费用" width="120" align="right">
            <template #default="{ row }">¥{{ Number(row.cost || 0).toFixed(4) }}</template>
          </el-table-column>
          <el-table-column prop="calls" label="调用次数" width="110" align="right" />
        </el-table>
      </template>
    </el-card>

    <el-card>
      <template #header>最近配额告警</template>
      <el-table v-if="alerts.length" :data="alerts" class="cost-table" size="small">
        <el-table-column prop="created_at" label="时间" width="180" />
        <el-table-column prop="user_id" label="用户" width="120" />
        <el-table-column label="阈值" width="90" align="center">
          <template #default="{ row }">{{ row.threshold }}%</template>
        </el-table-column>
        <el-table-column prop="action" label="动作" width="120" />
        <el-table-column label="用量 / 上限" width="160" align="right">
          <template #default="{ row }">
            {{ formatTokens(row.used_tokens) }} / {{ formatTokens(row.daily_quota) }}
          </template>
        </el-table-column>
      </el-table>
      <el-empty v-else description="暂无配额告警" :image-size="60" />
    </el-card>
  </div>
</template>

<script setup>
import { onMounted, ref } from "vue";
import { fetchAdminCost } from "../../api";

const groupBy = ref("date");
const days = ref(7);
const summary = ref(null);
const alerts = ref([]);
const loading = ref(true);
const error = ref(false);

const formatTokens = (value) => {
  const number = Number(value || 0);
  if (number >= 1_000_000) return `${(number / 1_000_000).toFixed(1)}M`;
  if (number >= 1_000) return `${(number / 1_000).toFixed(1)}K`;
  return String(number);
};

const load = async () => {
  loading.value = true;
  error.value = false;
  try {
    const payload = await fetchAdminCost({ groupBy: groupBy.value, days: days.value });
    summary.value = payload?.summary || null;
    alerts.value = payload?.recent_alerts || [];
  } catch {
    error.value = true;
  } finally {
    loading.value = false;
  }
};

onMounted(load);
</script>

<style scoped>
.admin-page {
  max-width: 960px;
}

.mb16 {
  margin-bottom: 16px;
}

.filter-row {
  align-items: center;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 14px;
}

.days-select {
  width: 120px;
}

.summary-grid {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
  margin-bottom: 14px;
}

.summary-item {
  background: #f7f8fa;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
  padding: 12px;
  text-align: center;
}

.summary-value {
  font-size: 22px;
  font-weight: 650;
}

.summary-label {
  color: #909399;
  font-size: 12px;
  margin-top: 4px;
}

.table-loading {
  color: #909399;
  padding: 24px 0;
  text-align: center;
}

.table-loading.error {
  color: #c2452f;
}

.cost-table {
  width: 100%;
}
</style>
