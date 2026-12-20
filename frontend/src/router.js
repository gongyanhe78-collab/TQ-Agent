// 前端路由：/ 聊天问答，/admin 管理员后台（角色守卫）。
import { createRouter, createWebHashHistory } from "vue-router";
import ChatView from "./views/ChatView.vue";
import AdminLayout from "./views/admin/AdminLayout.vue";
import AdminOverview from "./views/admin/AdminOverview.vue";
import AdminUsers from "./views/admin/AdminUsers.vue";
import AdminAuditLogs from "./views/admin/AdminAuditLogs.vue";
import AdminMemories from "./views/admin/AdminMemories.vue";
import AdminPrompts from "./views/admin/AdminPrompts.vue";
import AdminEvalTrends from "./views/admin/AdminEvalTrends.vue";
import AdminMonitor from "./views/admin/AdminMonitor.vue";
import AdminConfigs from "./views/admin/AdminConfigs.vue";
import AdminCost from "./views/admin/AdminCost.vue";
import { isAdminUser } from "./components/auth/authStore";

const router = createRouter({
  // 使用 hash 路由，避免刷新时后端 SPA fallback 与静态托管冲突。
  history: createWebHashHistory(),
  routes: [
    { path: "/", name: "chat", component: ChatView },
    {
      path: "/admin",
      name: "admin",
      component: AdminLayout,
      redirect: "/admin/overview",
      children: [
        { path: "overview", name: "admin-overview", component: AdminOverview },
        { path: "users", name: "admin-users", component: AdminUsers },
        { path: "audit", name: "admin-audit", component: AdminAuditLogs },
        { path: "memories", name: "admin-memories", component: AdminMemories },
        { path: "prompts", name: "admin-prompts", component: AdminPrompts },
        { path: "evals", name: "admin-evals", component: AdminEvalTrends },
        { path: "monitor", name: "admin-monitor", component: AdminMonitor },
        { path: "configs", name: "admin-configs", component: AdminConfigs },
        { path: "cost", name: "admin-cost", component: AdminCost },
      ],
    },
  ],
});

// 管理员后台守卫：未登录由 App.vue 统一拦截登录页；已登录但非管理员（手输 /admin）重定向聊天页。
router.beforeEach((to) => {
  if (to.path.startsWith("/admin") && !isAdminUser()) {
    return { path: "/" };
  }
  return true;
});

export default router;
