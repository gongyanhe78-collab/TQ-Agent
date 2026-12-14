// 轻量认证状态存储：供路由守卫与跨组件读取当前登录用户（登录态主源在 App.vue 的 useAuthSession）。
import { ref } from "vue";

export const currentUser = ref(null);

export const setCurrentUser = (user) => {
  currentUser.value = user || null;
};

export const clearCurrentUser = () => {
  currentUser.value = null;
};

// 是否具备管理员角色（admin / super_admin）；未传 user 时读全局存储。
export const isAdminUser = (user = currentUser.value) =>
  ["admin", "super_admin"].includes(String(user?.role || ""));

export default { currentUser, setCurrentUser, clearCurrentUser, isAdminUser };