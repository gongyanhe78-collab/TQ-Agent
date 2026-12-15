<template>
  <div class="admin-page">
    <el-card>
      <template #header>
        <div class="card-head">
          <span>长期记忆画像（memory_items）</span>
          <span class="total-hint">共 {{ total }} 个用户画像</span>
        </div>
      </template>

      <el-table v-loading="loading" :data="items" stripe>
        <el-table-column prop="user_id" label="用户 ID" min-width="180" show-overflow-tooltip />
        <el-table-column prop="username" label="用户名" width="130" show-overflow-tooltip />
        <el-table-column label="偏好摘要" min-width="280" show-overflow-tooltip>
          <template #default="{ row }">
            {{ formatPreferences(row.preferences) }}
          </template>
        </el-table-column>
        <el-table-column prop="profile_version" label="画像版本" width="90" />
        <el-table-column prop="memory_count" label="记忆条数" width="90" />
        <el-table-column prop="updated_at" label="更新时间" width="190" />
        <el-table-column label="操作" width="120" fixed="right">
          <template #default="{ row }">
            <el-button size="small" type="danger" plain @click="handleDelete(row)">删除</el-button>
          </template>
        </el-table-column>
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
import { ElMessage, ElMessageBox } from "element-plus";
import { deleteAdminMemory, fetchAdminMemories } from "../../api";

// 列表与分页状态。
const items = ref([]);
const total = ref(0);
const page = ref(1);
const pageSize = ref(50);
const loading = ref(false);

// preferences 为 JSON 对象，压缩成单行文本展示。
const formatPreferences = (preferences) => {
  if (!preferences || typeof preferences !== "object") return String(preferences ?? "");
  try {
    return JSON.stringify(preferences);
  } catch {
    return String(preferences);
  }
};

// 加载记忆画像列表。
const load = async () => {
  loading.value = true;
  try {
    const data = await fetchAdminMemories({
      limit: pageSize.value,
      offset: (page.value - 1) * pageSize.value,
    });
    items.value = data.items || [];
    total.value = data.total || 0;
  } catch (error) {
    ElMessage.error(error?.message || "记忆列表加载失败");
  } finally {
    loading.value = false;
  }
};

// 删除记忆：二次确认后调用接口，成功后刷新列表。
const handleDelete = async (row) => {
  try {
    await ElMessageBox.confirm(
      `确认删除用户「${row.display_name || row.user_id}」的长期记忆画像？该操作不可恢复。`,
      "删除记忆",
      { type: "warning", confirmButtonText: "确认删除", cancelButtonText: "取消" }
    );
  } catch {
    return;
  }
  try {
    await deleteAdminMemory(row.user_id);
    ElMessage.success("记忆画像已删除");
    if (items.value.length === 1 && page.value > 1) page.value -= 1;
    await load();
  } catch (error) {
    ElMessage.error(error?.message || "删除失败");
  }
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

.card-head {
  align-items: center;
  display: flex;
  justify-content: space-between;
}

.total-hint {
  color: #909399;
  font-size: 13px;
}

.pager {
  justify-content: flex-end;
  margin-top: 14px;
}
</style>