// 前端路由：/ 聊天问答，/dashboard 综合分析主页。
import { createRouter, createWebHashHistory } from "vue-router";
import ChatView from "./views/ChatView.vue";
import DashboardView from "./views/DashboardView.vue";

const router = createRouter({
  // 使用 hash 路由，避免刷新时后端 SPA fallback 与静态托管冲突。
  history: createWebHashHistory(),
  routes: [
    { path: "/", name: "chat", component: ChatView },
    { path: "/dashboard", name: "dashboard", component: DashboardView },
  ],
});

export default router;
