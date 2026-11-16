import { computed, onBeforeUnmount, ref } from "vue";

import {
  clearAccessToken,
  getApiErrorMessage,
  loginSession,
  logoutSession,
  refreshSession,
  registerSession,
  setAuthExpiredHandler,
} from "../../api";

// 认证状态只维护当前用户与恢复状态，业务数据清理由页面统一执行。
// 返回值：
//   user            当前登录用户（未登录为 null）
//   restoring       页面刷新后正在静默恢复登录态
//   submitting      登录/注册请求进行中
//   error           最近一次登录/恢复的错误文案
//   expired         是否因令牌过期被强制登出
//   isAuthenticated 是否已登录（计算属性）
//   restore/login/register/logout 对应动作
export const useAuthSession = ({ onExpired } = {}) => {
  const user = ref(null);
  const restoring = ref(true);
  const submitting = ref(false);
  const error = ref("");
  const expired = ref(false);

  const isAuthenticated = computed(() => Boolean(user.value));

  const releaseExpiredHandler = setAuthExpiredHandler(() => {
    if (!user.value) return;
    user.value = null;
    expired.value = true;
    error.value = "登录已过期，请重新登录";
    onExpired?.();
  });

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
    }
  };

  onBeforeUnmount(releaseExpiredHandler);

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