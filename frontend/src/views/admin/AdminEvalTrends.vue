<template>
  <div class="admin-page">
    <!-- 关键指标趋势折线图 -->
    <el-card class="mb16">
      <template #header>关键指标趋势（最近 {{ limit }} 次评测）</template>
      <div v-loading="loading" ref="chartBox" class="eval-chart"></div>
    </el-card>

    <!-- 评测记录表格 -->
    <el-card>
      <template #header>评测记录</template>
      <el-table v-loading="loading" :data="records" stripe>
        <el-table-column prop="recorded_at" label="时间" width="200" />
        <el-table-column prop="dataset_version" label="数据集" width="120" />
        <el-table-column label="门禁" width="90">
          <template #default="{ row }">
            <el-tag v-if="gatePassed(row)" type="success" size="small">通过</el-tag>
            <el-tag v-else type="danger" size="small">未通过</el-tag>
          </template>
        </el-table-column>
        <el-table-column label="路由准确率" width="110">
          <template #default="{ row }">{{ fmtRate(row.summary?.route_accuracy) }}</template>
        </el-table-column>
        <el-table-column label="个例命中率" width="110">
          <template #default="{ row }">{{ fmtRate(row.summary?.case_hit_rate) }}</template>
        </el-table-column>
        <el-table-column label="分块命中率" width="110">
          <template #default="{ row }">{{ fmtRate(row.summary?.chunk_hit_rate) }}</template>
        </el-table-column>
        <el-table-column label="MRR" width="90">
          <template #default="{ row }">{{ fmtRate(row.summary?.mrr) }}</template>
        </el-table-column>
        <el-table-column label="事实覆盖度" width="110">
          <template #default="{ row }">{{ fmtRate(row.summary?.required_fact_coverage) }}</template>
        </el-table-column>
        <el-table-column label="证据命中率" width="110">
          <template #default="{ row }">{{ fmtRate(row.summary?.evidence_id_hit_rate) }}</template>
        </el-table-column>
        <el-table-column prop="failure_count" label="失败数" width="90" />
      </el-table>
    </el-card>
  </div>
</template>

<script setup>
import { nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import * as echarts from "echarts";
import { ElMessage } from "element-plus";
import { fetchAdminEvalTrends } from "../../api";

// 列表与图表状态。
const records = ref([]);
const loading = ref(false);
const limit = 50;
const chartBox = ref(null);
let chart = null;

// 门禁判定（与 scripts/evaluate_runtime.py 的 gate_ok 阈值一致，全部 >= 0.8 才通过）。
const gatePassed = (row) => {
  const summary = row.summary || {};
  return (
    Number(summary.route_accuracy) >= 0.8 &&
    Number(summary.case_hit_rate) >= 0.8 &&
    Number(summary.required_fact_coverage) >= 0.8 &&
    Number(summary.citation_support_rate) >= 0.8
  );
};

// 比率格式化：小数 → 百分比；缺失显示「—」。
const fmtRate = (value) => {
  const num = Number(value);
  if (value === null || value === undefined || Number.isNaN(num)) return "—";
  return `${(num * 100).toFixed(1)}%`;
};

// 渲染折线图（路由准确率 / 个例命中率 / 事实覆盖度，旧 → 新）。
const renderChart = () => {
  if (!chartBox.value) return;
  if (!chart) chart = echarts.init(chartBox.value);
  const rows = [...records.value].reverse();
  const xLabels = rows.map((row) => (row.recorded_at || "").slice(0, 16));
  const toSeries = (key) =>
    rows.map((row) => {
      const num = Number(row.summary?.[key]);
      return Number.isNaN(num) ? null : Number(num.toFixed(3));
    });
  chart.setOption({
    tooltip: { trigger: "axis" },
    legend: { data: ["路由准确率", "个例命中率", "事实覆盖度"] },
    grid: { left: 50, right: 24, top: 40, bottom: 44 },
    xAxis: { type: "category", data: xLabels },
    yAxis: { type: "value", min: 0, max: 1 },
    series: [
      { name: "路由准确率", type: "line", smooth: true, data: toSeries("route_accuracy") },
      { name: "个例命中率", type: "line", smooth: true, data: toSeries("case_hit_rate") },
      { name: "事实覆盖度", type: "line", smooth: true, data: toSeries("required_fact_coverage") },
    ],
  });
};

// 加载评测趋势并渲染图表。
const load = async () => {
  loading.value = true;
  try {
    const data = await fetchAdminEvalTrends(limit);
    records.value = data.items || [];
    await nextTick();
    renderChart();
  } catch (error) {
    ElMessage.error(error?.message || "评测趋势加载失败");
  } finally {
    loading.value = false;
  }
};

// 窗口尺寸变化时自适应图表。
const handleResize = () => chart?.resize();

onMounted(() => {
  load();
  window.addEventListener("resize", handleResize);
});

onBeforeUnmount(() => {
  window.removeEventListener("resize", handleResize);
  chart?.dispose();
  chart = null;
});
</script>

<style scoped>
.admin-page {
  max-width: 1400px;
}

.mb16 {
  margin-bottom: 16px;
}

.eval-chart {
  height: 360px;
  width: 100%;
}
</style>