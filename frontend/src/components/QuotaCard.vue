<template>
  <div class="quota-card" :class="{ over: quota?.over_limit }">
    <div class="quota-title">
      <el-icon class="quota-icon"><Coin /></el-icon>
      <span>今日额度</span>
    </div>
    <div v-if="loading" class="quota-loading">加载中…</div>
    <div v-else-if="error" class="quota-error">额度加载失败</div>
    <template v-else>
      <div class="quota-remaining">
        {{ formatTokens(quota?.remaining_tokens ?? 0) }}
        <span class="quota-remaining-unit">token 剩余</span>
      </div>
      <el-progress
        :percentage="progressPercent"
        :status="progressStatus"
        :stroke-width="8"
        :show-text="false"
      />
      <div class="quota-meta">
        已用 {{ formatTokens(quota?.used_tokens ?? 0) }} / 上限 {{ formatTokens(quota?.daily_quota ?? 0) }}
      </div>
      <div v-if="quota?.over_limit" class="quota-warning">
        {{ quota?.downgrade ? "已超限，正在降级服务" : "已超限，请明天再试" }}
      </div>
      <div v-else-if="quota && quota.ratio >= 0.8" class="quota-warning">
        即将达到上限，请注意用量
      </div>
    </template>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from "vue";
import { Coin } from "@element-plus/icons-vue";
import { fetchMyUsage } from "../api";

const quota = ref(null);
const loading = ref(true);
const error = ref(false);

const formatTokens = (value) => {
  const number = Number(value || 0);
  if (number >= 1_000_000) return `${(number / 1_000_000).toFixed(1)}M`;
  if (number >= 1_000) return `${(number / 1_000).toFixed(1)}K`;
  return String(number);
};

const progressPercent = computed(() => {
  const ratio = Number(quota.value?.ratio || 0);
  return Math.min(100, Math.round(ratio * 100));
});

const progressStatus = computed(() => {
  if (quota.value?.over_limit) return "exception";
  if (Number(quota.value?.ratio || 0) >= 0.8) return "warning";
  return "success";
});

onMounted(async () => {
  try {
    const payload = await fetchMyUsage();
    quota.value = payload?.quota || null;
  } catch {
    error.value = true;
  } finally {
    loading.value = false;
  }
});
</script>

<style scoped>
.quota-card {
  background: rgba(251, 251, 250, 0.94);
  border: 1px solid #deded9;
  border-radius: 8px;
  color: #3b3b38;
  min-width: 176px;
  padding: 10px 12px;
}

.quota-card.over {
  border-color: #e88080;
}

.quota-title {
  align-items: center;
  color: #6f6f6a;
  display: flex;
  font-size: 12px;
  gap: 4px;
  margin-bottom: 6px;
}

.quota-icon {
  font-size: 14px;
}

.quota-loading,
.quota-error {
  color: #8f8f8a;
  font-size: 12px;
  padding: 4px 0;
}

.quota-remaining {
  font-size: 20px;
  font-weight: 650;
  line-height: 1.3;
}

.quota-remaining-unit {
  color: #8f8f8a;
  font-size: 12px;
  font-weight: 400;
  margin-left: 4px;
}

.quota-meta {
  color: #8f8f8a;
  font-size: 11px;
  margin-top: 4px;
}

.quota-warning {
  color: #c2452f;
  font-size: 11px;
  margin-top: 4px;
}
</style>
