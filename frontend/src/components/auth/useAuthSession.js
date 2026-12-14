import { computed, onBeforeUnmount, ref, watch } from "vue";

import {
  clearAccessToken,
  getApiErrorMessage,
  loginSession,
  logoutSession,
  refreshSession,
  registerSession,
  setAuthExpiredHandler,
} from "../../api";
import { setCurrentUser } from "./authStore";

// 模块级共享认证状态：App.vue、ChatView、AdminLayout 等会各自调用 useAuthSession，
// 若每实例持有独立 user ref，会出现「一处退出、另一处仍显示已登录」的状态分叉。
// 这里把状态提升为模块级单例，所有实例读写同一份；退出/登录在任何页面都全局生效。
const user = ref(null);
const restoring = ref(true);
const submitting = ref(false);
const error = ref("");
const expired = ref(false);

// 过期回调使用引用计数：多个实例共享同一个 handler（闭包操作模块级状态），
// 只有最后一个实例卸载时才真正解绑，避免中途解绑导致后续 401 过期通知丢失。
let handlerRefCount = 0;
let releaseExpiredHandler = () => {};

const acquireExpiredHandler = (onExpired) => {
  handlerRefCount += 1;
  if (handlerRefCount === 1) {
    releaseExpiredHandler = setAuthExpiredHandler(() => {
      if (!user.value) return;
      user.value = null;
      expired.value = true;
      error.value = "登录已过期，请重新登录";
      setCurrentUser(null);
      onExpired?.();
    });
  }
  // 返回解绑函数：计数减到 0 才真正解绑。
  return () => {
    handlerRefCount = Math.max(0, handlerRefCount - 1);
    if (handlerRefCount === 0) releaseExpiredHandler();
  };
};

// 认证状态只维护当前用户与恢复状态，业务数据清理由页面统一执行。
// 返回值：
//   user            当前登录用户（未登录为 null，全局共享）
//   restoring       页面刷新后正在静默恢复登录态
//   submitting      登录/注册请求进行中
//   error           最近一次登录/恢复的错误文案
//   expired         是否因令牌过期被强制登出
//   isAuthenticated 是否已登录（计算属性）
//   restore/login/register/logout 对应动作
export const useAuthSession = ({ onExpired } = {}) => {
  const isAuthenticated = computed(() => Boolean(user.value));

  // 登录态主源同步到全局存储，供路由守卫与 UserMenu 读取角色。
  // 只在「已登录」时写全局，避免新实例挂载时的 null 覆盖已有登录态；
  // 退出/过期导致的清空在 logout 与过期回调里显式执行。
  watch(
    user,
    (value) => {
      if (value) setCurrentUser(value);
    },
    { immediate: true }
  );

  const releaseHandler = acquireExpiredHandler(onExpired);

  const restore = async () => {
    restoring.value = true;
    error.value = "";
    try {
      const session = await refreshSession();
      user.value = session?.user || null;
      expired.value = false;
      return Boolean(user.value);
    } catch (restoreError) {
      user.value = null;
      // 首次访问没有刷新 Cookie 时后端返回 401，这属于未登录而非异常。
      const status = Number(restoreError?.status || restoreError?.response?.status || 0);
      if (status !== 401) {
        error.value = getApiErrorMessage(restoreError, "无法恢复登录状态");
      }
      return false;
    } finally {
      restoring.value = false;
    }
  };

  const login = async (credentials) => {
    submitting.value = true;
    error.value = "";
    try {
      const session = await loginSession(credentials.username, credentials.password);
      user.value = session?.user || null;
      expired.value = false;
      return user.value;
    } catch (loginError) {
      error.value = getApiErrorMessage(loginError, "登录失败");
      throw loginError;
    } finally {
      submitting.value = false;
    }
  };

  const register = async (credentials) => {
    submitting.value = true;
    error.value = "";
    try {
      const session = await registerSession(credentials.username, credentials.password);
      user.value = session?.user || null;
      expired.value = false;
      return user.value;
    } catch (registerError) {
      error.value = getApiErrorMessage(registerError, "注册失败");
      throw registerError;
    } finally {
      submitting.value = false;
    }
  };

  const logout = async () => {
    try {
      await logoutSession();
    } finally {
      clearAccessToken();
      user.value = null;
      expired.value = false;
      error.value = "";
      setCurrentUser(null);
    }
  };

  onBeforeUnmount(releaseHandler);

  return {
    user,
    restoring,
    submitting,
    error,
    expired,
    isAuthenticated,
    restore,
    login,
    register,
    logout,
  };
};