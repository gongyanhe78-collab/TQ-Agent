"""FastAPI 认证、会话与记忆依赖注入。"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, Request

from app.services.auth_service import InvalidCredentials


def get_services(request: Request) -> Any:
    """返回当前应用生命周期创建的服务容器。

    参数说明：
        request: FastAPI 请求，从 app.state.container 读取容器。
    返回：
        ServiceContainer；未就绪时抛出 503。
    """
    services = getattr(request.app.state, "container", None)
    if services is None:
        raise HTTPException(status_code=503, detail="应用服务尚未就绪")
    return services


ServicesDep = Annotated[Any, Depends(get_services)]


def _bearer_token(request: Request) -> str:
    """从标准 Authorization 头提取访问令牌。"""
    value = str(request.headers.get("authorization") or "").strip()
    scheme, separator, token = value.partition(" ")
    if not separator or scheme.lower() != "bearer" or not token.strip():
        return ""
    return token.strip()


def _anonymous_user() -> dict[str, Any]:
    """auth_enabled=False 时返回的匿名用户，便于本地联调与测试。"""
    return {
        "user_id": "anonymous",
        "username": "anonymous",
        "role": "user",
        "status": "active",
    }


def get_current_user(request: Request, services: ServicesDep) -> dict[str, Any]:
    """校验访问令牌并返回当前用户；auth 关闭时放行匿名用户。

    参数说明：
        request: FastAPI 请求。
        services: 服务容器。
    返回：
        当前用户字典（不含密码哈希）。
    """
    settings = getattr(services, "settings", None)
    if settings is not None and not bool(getattr(settings, "auth_enabled", True)):
        return _anonymous_user()
    token = _bearer_token(request)
    if not token:
        raise HTTPException(
            status_code=401,
            detail="需要登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return services.auth_service.get_current_user(token)
    except InvalidCredentials as exc:
        raise HTTPException(
            status_code=401,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


CurrentUserDep = Annotated[dict[str, Any], Depends(get_current_user)]


def get_optional_user(
    request: Request,
    services: ServicesDep,
) -> dict[str, Any] | None:
    """读取可选认证用户，仅用于明确允许匿名的公开接口。"""
    if not _bearer_token(request):
        return None
    return get_current_user(request, services)


OptionalUserDep = Annotated[dict[str, Any] | None, Depends(get_optional_user)]


def get_session_store(services: ServicesDep, user: CurrentUserDep) -> Any:
    """构造绑定当前用户的会话仓储，禁止请求体指定用户身份。"""
    factory = getattr(services, "session_store_for", None)
    if factory is None:
        raise HTTPException(status_code=503, detail="会话存储尚未就绪")
    return factory(str(user["user_id"]))


SessionStoreDep = Annotated[Any, Depends(get_session_store)]


def get_session_persistence(services: ServicesDep) -> Any:
    """返回进程级会话持久化服务（Redis 写缓冲 + 异步落 PG）。"""
    persistence = getattr(services, "session_persistence", None)
    if persistence is None:
        raise HTTPException(status_code=503, detail="会话持久化尚未就绪")
    return persistence


SessionPersistenceDep = Annotated[Any, Depends(get_session_persistence)]


def get_memory_service(services: ServicesDep, user: CurrentUserDep) -> Any:
    """构造绑定当前用户的长期记忆服务。"""
    factory = getattr(services, "memory_service_for", None)
    if factory is None:
        raise HTTPException(status_code=503, detail="长期记忆服务尚未就绪")
    return factory(str(user["user_id"]))


MemoryServiceDep = Annotated[Any, Depends(get_memory_service)]
