<template>
  <el-container class="admin-layout">
    <el-aside width="210px" class="admin-aside">
      <div class="admin-brand">🛡️ 管理员后台</div>
      <el-menu :default-active="activeMenu" router class="admin-menu">
        <el-menu-item index="/admin/overview">
          <el-icon><DataBoard /></el-icon><span>总览</span>
        </el-menu-item>
        <el-menu-item index="/admin/users">
          <el-icon><User /></el-icon><span>用户管理</span>
        </el-menu-item>
        <el-menu-item index="/admin/audit">
          <el-icon><Document /></el-icon><span>审计日志</span>
        </el-menu-item>
        <el-menu-item index="/admin/memories">
          <el-icon><Memo /></el-icon><span>记忆治理</span>
        </el-menu-item>
        <el-menu-item index="/admin/prompts">
          <el-icon><EditPen /></el-icon><span>Prompt 版本</span>
        </el-menu-item>
        <el-menu-item index="/admin/configs">
          <el-icon><Setting /></el-icon><span>灰度配置</span>
        </el-menu-item>
        <el-menu-item index="/admin/evals">
          <el-icon><TrendCharts /></el-icon><span>评测趋势</span>
        </el-menu-item>
        <el-menu-item index="/admin/monitor">
          <el-icon><Monitor /></el-icon><span>监控看板</span>
        </el-menu-item>
        <el-menu-item index="/admin/cost">
          <el-icon><Money /></el-icon><span>成本看板</span>
        </el-menu-item>
      </el-menu>
    </el-aside>
    <el-container class="admin-body">
      <el-header class="admin-header">
        <div class="admin-header-title">管理员后台</div>
        <div class="admin-header-actions">
          <el-button size="small" @click="goChat">← 返回聊天</el-button>
          <el-button size="small" type="danger" plain @click="handleLogout">退出登录</el-button>
        </div>
      </el-header>
      <el-main class="admin-main">
        <router-view />
      </el-main>
    </el-container>
  </el-container>
</template>

<script setup>
import { computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import { ElMessage } from "element-plus";
import {
  DataBoard,
  Document,
  EditPen,
  Memo,
  Money,
  Monitor,
  Setting,
  TrendCharts,
  User,
} from "@element-plus/icons-vue";
import { useAuthSession } from "../../components/auth/useAuthSession";

const route = useRoute();
const router = useRouter();
const { logout } = useAuthSession();

const activeMenu = computed(() => route.path);

const goChat = () => {
  router.push("/");
};

const handleLogout = async () => {
  await logout();
  ElMessage.success("已退出登录");
  router.push("/");
};
</script>

<style scoped>
.admin-layout {
  height: 100vh;
}

.admin-aside {
  background: #23232f;
  color: #ffffff;
  display: flex;
  flex-direction: column;
}

.admin-brand {
  align-items: center;
  color: #ffffff;
  display: flex;
  font-size: 15px;
  font-weight: 650;
  height: 56px;
  padding: 0 16px;
}

.admin-menu {
  background: transparent;
  border-right: none;
  flex: 1;
}

.admin-menu :deep(.el-menu-item) {
  color: #c6c6d2;
}

.admin-menu :deep(.el-menu-item.is-active) {
  background: #3a3a4a;
  color: #ffffff;
}

.admin-menu :deep(.el-menu-item:hover) {
  background: #2f2f3d;
  color: #ffffff;
}

.admin-body {
  background: #f5f6f8;
}

.admin-header {
  align-items: center;
  background: #ffffff;
  border-bottom: 1px solid #e4e7ed;
  display: flex;
  justify-content: space-between;
}

.admin-header-title {
  font-size: 15px;
  font-weight: 600;
  color: #303133;
}

.admin-header-actions {
  display: flex;
  gap: 8px;
}

.admin-main {
  overflow-y: auto;
  padding: 18px;
}
</style>
