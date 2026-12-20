"""重建版 FastAPI 应用工厂。"""

from __future__ import annotations

import pathlib
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes.auth import router as auth_router
from app.api.routes.query import router as query_router
from app.api.routes.reports import reports_router
from app.api.routes.sessions import router as sessions_router
from app.api.routes.shares import share_router
from app.api.routes.memories import router as memories_router
from app.api.routes.admin import router as admin_router
from app.api.routes.prompts import router as prompts_router
from app.api.routes.admin_metrics import router as admin_metrics_router
from app.api.routes.admin_configs import router as admin_configs_router
from app.api.routes.usage import router as usage_router
from app.agents.smart_case_match.router import router as smart_case_match_router
from app.core.config import Settings
from app.core.langfuse import get_langfuse, set_request_id
from app.observability.context import bind_request_context, reset_request_context
from app.observability.logging import configure_logging
from app.observability.metrics import render_metrics
from app.observability.middleware import metrics_middleware
from app.services.container import build_container


def create_app(settings: Settings | None = None) -> FastAPI:
    """创建运行期应用并注册依赖生命周期。

    参数说明：
        settings: 可选配置覆盖；为空时从 .env 与环境变量读取。
    """
    resolved = settings or Settings.from_env()
    configure_logging(resolved)
    # 进程启动即初始化 Langfuse 客户端（未配置 key 时为 None，埋点自动禁用）。
    get_langfuse(resolved)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """进程启动时构造服务容器，关闭时释放进程级资源。"""
        container = build_container(resolved)
        app.state.container = container
        # 长期画像提取：启动后端兜底扫描循环（幂等；事件循环内运行）。
        extract_tasks_for = getattr(container, "profile_extract_tasks_for", None)
        if extract_tasks_for is not None:
            extract_service = extract_tasks_for()
            if extract_service is not None:
                try:
                    extract_service.start_sweep()
                except Exception:  # noqa: BLE001 - 启动失败不影响主进程
                    pass
        yield
        # P5：取消尚未完成的会话反馈归一化后台任务。
        tasks_for = getattr(container, "feedback_tasks_for", None)
        if tasks_for is not None:
            service = tasks_for("anonymous")
            if service is not None:
                try:
                    service.close()
                except Exception:  # noqa: BLE001 - 关闭失败不影响进程退出
                    pass
        # 长期画像提取：取消后台任务与扫描循环，释放提取线程池。
        extract_tasks_for = getattr(container, "profile_extract_tasks_for", None)
        if extract_tasks_for is not None:
            extract_service = extract_tasks_for()
            if extract_service is not None:
                try:
                    extract_service.close()
                except Exception:  # noqa: BLE001 - 关闭失败不影响进程退出
                    pass

    app = FastAPI(
        title="山西省气象灾害个例智能问答 API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.middleware("http")(metrics_middleware)
    app.include_router(auth_router)
    app.include_router(query_router)
    app.include_router(sessions_router)
    app.include_router(share_router)
    app.include_router(reports_router)
    app.include_router(smart_case_match_router)
    app.include_router(memories_router)
    app.include_router(admin_router)
    app.include_router(prompts_router)
    app.include_router(admin_metrics_router)
    app.include_router(admin_configs_router)
    app.include_router(usage_router)

    @app.middleware("http")
    async def trace_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """生成/透传 X-Request-Id，注入请求观测上下文（T09 统一标识）。

        参数说明：
            request: 进入的 HTTP 请求。
            call_next: 后续处理链。
        返回：
           处理后的响应；响应头回写 X-Request-Id。
        """
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        set_request_id(request_id)
        # 绑定请求级共享状态；真实 Langfuse Trace ID 由根 observation 创建后回写。
        token = bind_request_context(request_id)
        try:
            response = await call_next(request)
        finally:
            reset_request_context(token)
        response.headers["X-Request-Id"] = request_id
        return response

    @app.get("/health", tags=["system"])
    def health() -> dict[str, object]:
        """返回不依赖外部连接的进程存活与配置状态。"""
        return {
            "status": "ok",
            "chat_configured": bool(resolved.dashscope_api_key),
            "milvus_uri": resolved.milvus_uri,
            "postgres_db": resolved.postgres_db,
            "object_endpoint": resolved.object_endpoint,
            "langfuse_enabled": resolved.langfuse_enabled,
        }

    @app.get("/metrics", tags=["system"], include_in_schema=False)
    def metrics() -> Response:
        """输出 Prometheus exposition 文本。"""
        return Response(
            content=render_metrics(),
            media_type="text/plain; version=0.0.4",
        )

    # 前端静态托管：frontend/dist 存在时挂载资源并做 SPA fallback，
    # 使单进程 uvicorn 同时服务页面与 API；dist 不存在时跳过（纯 API 模式）。
    # 注意：该块必须放在 /health 等具体路由之后注册，否则 catch-all 会先拦截。
    frontend_dist = pathlib.Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if frontend_dist.is_dir():
        assets_dir = frontend_dist / "assets"
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=assets_dir),
                name="frontend-assets",
            )

        @app.get("/", include_in_schema=False, response_model=None)
        def index() -> Response:
            """返回前端入口页。"""
            return FileResponse(frontend_dist / "index.html")

        @app.get("/{full_path:path}", include_in_schema=False, response_model=None)
        def spa_fallback(full_path: str) -> Response:
            """未匹配到 API 的路径回退到前端入口（SPA 前端路由）。"""
            if full_path.startswith(("api/", "health")):
                return Response(status_code=404)
            return FileResponse(frontend_dist / "index.html")

    return app


app = create_app()
