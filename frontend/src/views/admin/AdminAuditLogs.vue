<template>
  <div class="admin-page">
    <!-- 过滤栏：按用户 ID / 操作类型过滤 -->
    <el-card class="mb16">
      <div class="filter-bar">
        <el-input
          v-model="filters.user_id"
          placeholder="按用户 ID 过滤"
          clearable
          style="width: 220px"
          @keyup.enter="handleSearch"
          @clear="handleSearch"
        />
        <el-input
          v-model="filters.action"
          placeholder="按操作类型过滤（如 update_role）"
          clearable
          style="width: 260px"
          @keyup.enter="handleSearch"
          @clear="handleSearch"
        />
        <el-button type="primary" @click="handleSearch">查询</el-button>
        <el-button @click="handleReset">重置</el-button>
        <span class="total-hint">共 {{ total }} 条</span>
      </div>
    </el-card>

    <!-- 审计日志表格（只读） -->
    <el-card>
      <el-table v-loading="loading" :data="items" stripe>
        <el-table-column prop="created_at" label="时间" width="190" />
        <el-table-column prop="user_id" label="操作人" min-width="180" show-overflow-tooltip />
        <el-table-column prop="action" label="操作" width="150">
          <template #default="{ row }">
            <el-tag size="small" effect="plain">{{ row.action }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="target_type" label="对象类型" width="120" />
        <el-table-column prop="target_id" label="对象 ID" min-width="160" show-overflow-tooltip />
        <el-table-column label="详情" min-width="220" show-overflow-tooltip>
          <template #default="{ row }">
            {{ formatDetail(row.detail) }}
          </template>
        </el-table-column>
        <el-table-column prop="ip" label="IP" width="130" />
      </el-table>

      <el-pagination
        class="pager"
        layout="total, prev, pager, next"
        :total="total"
        :page-size="pageSize"
        :current-page="page"
        @current-change="handlePageChange"
      />
    </el-card>
  </div>
</template>

<script setup>
import { onMounted, ref } from "vue";
import { ElMessage } from "element-plus";
import { fetchAdminAuditLogs } from "../../api";

// 列表与分页状态。
const items = ref([]);
const total = ref(0);
const page = ref(1);
const pageSize = ref(50);
const loading = ref(false);

// 过滤条件（user_id / action）。
const filters = ref({ user_id: "", action: "" });

// detail 为 JSON 对象，压缩成单行文本展示。
const formatDetail = (detail) => {
  if (!detail || typeof detail !== "object") return String(detail ?? "");
  try {
    return JSON.stringify(detail);
  } catch {
    return String(detail);
  }
};

// 加载审计日志。
const load = async () => {
  loading.value = true;
  try {
    const data = await fetchAdminAuditLogs({
      user_id: filters.value.user_id,
      action: filters.value.action,
      limit: pageSize.value,
      offset: (page.value - 1) * pageSize.value,
    });
    items.value = data.items || [];
    total.value = data.total || 0;
  } catch (error) {
    ElMessage.error(error?.message || "审计日志加载失败");
  } finally {
    loading.value = false;
  }
};

// 查询/重置/翻页。
const handleSearch = () => {
  page.value = 1;
  load();
};

const handleReset = () => {
  filters.value = { user_id: "", action: "" };
  page.value = 1;
  load();
};

const handlePageChange = (nextPage) => {
  page.value = nextPage;
  load();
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

.filter-bar {
  align-items: center;
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.total-hint {
  color: #909399;
  font-size: 13px;
  margin-left: 8px;
}

.pager {
  justify-content: flex-end;
  margin-top: 14px;
}
</style>