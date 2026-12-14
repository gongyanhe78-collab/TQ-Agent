<template>
  <div class="admin-page">
    <!-- 搜索栏：按用户名关键字过滤 -->
    <el-card class="mb16">
      <div class="filter-bar">
        <el-input
          v-model="keyword"
          placeholder="按用户名搜索"
          clearable
          style="width: 260px"
          @keyup.enter="handleSearch"
          @clear="handleSearch"
        />
        <el-button type="primary" @click="handleSearch">查询</el-button>
        <el-button @click="handleReset">重置</el-button>
        <span class="total-hint">共 {{ total }} 个用户</span>
      </div>
    </el-card>

    <!-- 用户表格 -->
    <el-card>
      <el-table v-loading="loading" :data="items" stripe>
        <el-table-column prop="username" label="用户名" min-width="140" />
        <el-table-column prop="user_id" label="用户 ID" min-width="200" show-overflow-tooltip />
        <el-table-column label="角色" width="150">
          <template #default="{ row }">
            <el-select
              v-model="row.role"
              size="small"
              :disabled="row.user_id === currentUserId"
              @change="handleRoleChange(row)"
            >
              <el-option v-for="opt in roleOptions" :key="opt.value" :label="opt.label" :value="opt.value" />
            </el-select>
          </template>
        </el-table-column>
        <el-table-column label="状态" width="120">
          <template #default="{ row }">
            <el-switch
              v-model="row.status"
              active-value="active"
              inactive-value="disabled"
              :disabled="row.user_id === currentUserId"
              active-text="启用"
              inactive-text="禁用"
              @change="handleStatusChange(row)"
            />
          </template>
        </el-table-column>
        <el-table-column prop="created_at" label="创建时间" width="190" />
      </el-table>

      <!-- 分页 -->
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
import { computed, onMounted, ref } from "vue";
import { ElMessage, ElMessageBox } from "element-plus";
import { fetchAdminUsers, updateAdminUserRole, updateAdminUserStatus } from "../../api";
import { currentUser } from "../../components/auth/authStore";

// 列表与分页状态。
const items = ref([]);
const total = ref(0);
const page = ref(1);
const pageSize = ref(50);
const keyword = ref("");
const loading = ref(false);

// 当前登录管理员 ID（用于自我保护：不能改自己/禁自己）。
const currentUserId = computed(() => String(currentUser.value?.user_id || ""));

// 角色选项（与后端 ROLE_USER/ROLE_ADMIN/ROLE_SUPER_ADMIN 对应）。
const roleOptions = [
  { value: "user", label: "普通用户" },
  { value: "admin", label: "管理员" },
  { value: "super_admin", label: "超级管理员" },
];

const roleLabel = (value) => roleOptions.find((opt) => opt.value === value)?.label || value;

// 加载用户列表。
const load = async () => {
  loading.value = true;
  try {
    const data = await fetchAdminUsers({
      keyword: keyword.value,
      limit: pageSize.value,
      offset: (page.value - 1) * pageSize.value,
    });
    items.value = data.items || [];
    total.value = data.total || 0;
  } catch (error) {
    ElMessage.error(error?.message || "用户列表加载失败");
  } finally {
    loading.value = false;
  }
};

// 搜索/重置/翻页。
const handleSearch = () => {
  page.value = 1;
  load();
};

const handleReset = () => {
  keyword.value = "";
  page.value = 1;
  load();
};

const handlePageChange = (nextPage) => {
  page.value = nextPage;
  load();
};

// 修改角色：自我保护 + 二次确认，成功后回填返回的用户信息。
const handleRoleChange = async (row) => {
  if (row.user_id === currentUserId.value) {
    ElMessage.warning("不能修改自己的角色（防止把管理员锁死）");
    await load();
    return;
  }
  try {
    await ElMessageBox.confirm(
      `确认将用户「${row.username}」的角色改为「${roleLabel(row.role)}」？`,
      "修改角色",
      { type: "warning", confirmButtonText: "确认修改", cancelButtonText: "取消" }
    );
  } catch {
    await load();
    return;
  }
  try {
    const result = await updateAdminUserRole(row.user_id, row.role);
    Object.assign(row, result.user);
    ElMessage.success("角色已更新");
  } catch (error) {
    ElMessage.error(error?.message || "角色更新失败");
    await load();
  }
};

// 启用/禁用：自我保护 + 二次确认。
const handleStatusChange = async (row) => {
  if (row.user_id === currentUserId.value && row.status === "disabled") {
    ElMessage.warning("不能禁用自己（防止把管理员锁死）");
    await load();
    return;
  }
  const actionText = row.status === "disabled" ? "禁用" : "启用";
  try {
    await ElMessageBox.confirm(
      `确认${actionText}用户「${row.username}」？`,
      `用户${actionText}`,
      { type: "warning", confirmButtonText: `确认${actionText}`, cancelButtonText: "取消" }
    );
  } catch {
    await load();
    return;
  }
  try {
    const result = await updateAdminUserStatus(row.user_id, row.status);
    Object.assign(row, result.user);
    ElMessage.success(`用户已${actionText}`);
  } catch (error) {
    ElMessage.error(error?.message || "状态更新失败");
    await load();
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

.filter-bar {
  align-items: center;
  display: flex;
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