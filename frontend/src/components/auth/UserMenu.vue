<template>
  <el-dropdown trigger="click" placement="bottom-end" @command="handleCommand">
    <button class="user-trigger" type="button" aria-label="打开账号菜单">
      <span class="user-avatar" aria-hidden="true">{{ initial }}</span>
      <span class="user-name">{{ username }}</span>
      <el-icon class="user-arrow" aria-hidden="true"><ArrowDown /></el-icon>
    </button>
    <template #dropdown>
      <el-dropdown-menu>
        <el-dropdown-item v-if="isAdmin" command="admin" :icon="Setting">管理后台</el-dropdown-item>
        <el-dropdown-item command="memories" :icon="Memo">记忆管理</el-dropdown-item>
        <el-dropdown-item command="logout" :icon="SwitchButton">退出登录</el-dropdown-item>
      </el-dropdown-menu>
    </template>
  </el-dropdown>
</template>

<script setup>
import { computed } from "vue";
import { ArrowDown, Memo, Setting, SwitchButton } from "@element-plus/icons-vue";
import { isAdminUser } from "./authStore";

const props = defineProps({
  user: {
    type: Object,
    default: () => ({}),
  },
});

const emit = defineEmits(["logout", "memories", "admin"]);
const username = computed(() => String(props.user?.username || "当前用户"));
const initial = computed(() => username.value.slice(0, 1).toUpperCase());
// 管理员入口：优先看组件传入的 user，未传入时读全局登录态（ChatView 实例的 user 可能为空）。
const isAdmin = computed(() => isAdminUser(props.user) || isAdminUser());

const handleCommand = (command) => {
  if (command === "memories") emit("memories");
  if (command === "admin") emit("admin");
  if (command === "logout") emit("logout");
};
</script>

<style scoped>
.user-trigger {
  align-items: center;
  background: rgba(251, 251, 250, 0.94);
  border: 1px solid #deded9;
  border-radius: 7px;
  color: #3b3b38;
  cursor: pointer;
  display: flex;
  gap: 8px;
  height: 34px;
  max-width: 190px;
  padding: 3px 8px 3px 4px;
}

.user-trigger:hover,
.user-trigger:focus-visible {
  background: #f0f0ed;
  border-color: #cbcbc5;
  outline: none;
}

.user-avatar {
  align-items: center;
  background: #343432;
  border-radius: 5px;
  color: #ffffff;
  display: flex;
  flex: 0 0 26px;
  font-size: 12px;
  font-weight: 650;
  height: 26px;
  justify-content: center;
}

.user-name {
  font-size: 13px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.user-arrow {
  color: #85857f;
  flex: 0 0 auto;
  font-size: 12px;
}

@media (max-width: 760px) {
  .user-trigger {
    max-width: 44px;
    padding-right: 7px;
  }

  .user-name,
  .user-arrow {
    display: none;
  }
}
</style>