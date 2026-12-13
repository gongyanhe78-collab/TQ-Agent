<template>
  <!-- 刷新后静默恢复登录态期间显示占位，避免闪烁。 -->
  <div v-if="restoring" class="boot-screen">
    <span class="boot-weather" aria-hidden="true">🌦️</span>
    <p>正在恢复登录状态…</p>
  </div>

  <LoginScreen
    v-else-if="!isAuthenticated"
    :loading="submitting"
    :error="error"
    @submit="handleAuthSubmit"
  />

  <router-view v-else />
</template>

<script setup>
import { onMounted } from "vue";
import { ElMessage } from "element-plus";
import LoginScreen from "./components/auth/LoginScreen.vue";
import { useAuthSession } from "./components/auth/useAuthSession";
import { getApiErrorMessage } from "./api";

const {
  user,
  restoring,
  submitting,
  error,
  isAuthenticated,
  restore,
  login,
  register,
  logout,
} = useAuthSession();

onMounted(async () => {
  await restore();
});

// 登录 / 注册统一入口：LoginScreen 通过 mode 区分。
const handleAuthSubmit = async (credentials) => {
  try {
    if (credentials.mode === "register") {
      await register(credentials);
      ElMessage.success("注册成功，欢迎使用");
    } else {
      await login(credentials);
    }
  } catch (authError) {
    // 错误文案已由 useAuthSession 写入 error，这里只做非阻塞提示。
    ElMessage.error(getApiErrorMessage(authError, "操作失败"));
  }
};
</script>

<style scoped>
.boot-screen {
  align-items: center;
  background: #fbfbfa;
  color: #74746e;
  display: flex;
  flex-direction: column;
  font-size: 13px;
  gap: 10px;
  height: 100vh;
  justify-content: center;
}

.boot-weather {
  font-size: 26px;
}
</style>
