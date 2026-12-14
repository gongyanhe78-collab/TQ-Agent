<template>
  <div class="admin-page">
    <el-alert
      class="mb16"
      title="监控入口说明"
      type="info"
      :closable="false"
      show-icon
      description="监控系统运行在 Docker 内，页面通过宿主端口跳转访问。首次打开 Grafana 请使用账号 admin / 密码 admin123 登录。指标面板在「无事件」时显示 No data 属正常现象（限流/熔断/告警等计数指标只在事件发生后才有数据）。"
    />

    <!-- 主入口：Grafana -->
    <el-card class="mb16">
      <template #header>指标可视化看板（Grafana）</template>
      <div class="monitor-row">
        <el-button type="primary" size="large" @click="openLink('http://localhost:3002')">
          打开 Grafana 看板
        </el-button>
        <span class="monitor-hint">http://localhost:3002 · 账号 admin / admin123</span>
      </div>
    </el-card>

    <!-- 次级入口：Prometheus / Alertmanager -->
    <el-card>
      <template #header>原始查询与告警管理</template>
      <div class="monitor-grid">
        <div class="monitor-item">
          <div class="monitor-name">Prometheus（指标原始查询 / 表达式浏览器）</div>
          <div class="monitor-url">http://localhost:9090</div>
          <el-button @click="openLink('http://localhost:9090')">打开 Prometheus</el-button>
        </div>
        <div class="monitor-item">
          <div class="monitor-name">Alertmanager（告警接收与静默管理）</div>
          <div class="monitor-url">http://localhost:9093</div>
          <el-button @click="openLink('http://localhost:9093')">打开 Alertmanager</el-button>
        </div>
      </div>
    </el-card>
  </div>
</template>

<script setup>
// 新标签页打开外部监控地址（不做 iframe 内嵌，避免 Grafana X-Frame-Options 白屏）。
const openLink = (url) => {
  window.open(url, "_blank", "noopener,noreferrer");
};
</script>

<style scoped>
.admin-page {
  max-width: 900px;
}

.mb16 {
  margin-bottom: 16px;
}

.monitor-row {
  align-items: center;
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
}

.monitor-hint {
  color: #909399;
  font-size: 13px;
}

.monitor-grid {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
}

.monitor-item {
  background: #f7f8fa;
  border: 1px solid #e4e7ed;
  border-radius: 8px;
  padding: 16px;
}

.monitor-name {
  color: #303133;
  font-size: 14px;
  font-weight: 600;
}

.monitor-url {
  color: #409eff;
  font-family: Consolas, Monaco, monospace;
  font-size: 12px;
  margin: 6px 0 12px;
}
</style>