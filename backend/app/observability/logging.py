"""请求上下文日志格式化与脱敏。"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from app.observability.context import current_context


_SECRET_PATTERNS = (
    re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)([^\s,;]+)"),
    re.compile(
        r"(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
        r"token|cookie|set-cookie)\s*[=:]\s*)([^\s,;]+)"
    ),
    re.compile(r"(?i)(bearer\s+)([^\s,;]+)"),
)


def sanitize_text(value: Any) -> str:
    """压缩单行、脱敏凭据并截断超长日志正文。"""
    text = str(value if value is not None else "").replace("\r", " ").replace("\n", " ")
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(r"\1[已脱敏]", text)
    text = re.sub(r" +", " ", text).strip()
    return text[:200] + "…[已截断]" if len(text) > 200 else text


class ContextLogFilter(logging.Filter):
    """把请求关联字段注入日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        """注入 request_id、trace_id 等固定字段。"""
        context = current_context()
        record.request_id = context.request_id
        record.trace_id = context.trace_id
        record.user_id = context.user_id
        record.org_id = context.org_id
        record.agent_type = context.agent_type
        record.route = context.route
        record.stage = context.stage
        record.span_id = context.span_id
        record.session_id = context.session_id
        record.run_id = context.run_id
        return True


class JsonContextFormatter(logging.Formatter):
    """输出单行 JSON 日志并对正文脱敏。"""

    def format(self, record: logging.LogRecord) -> str:
        """生成结构化日志行。"""
        context = current_context()
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_text(record.getMessage()),
            "request_id": sanitize_text(getattr(record, "request_id", context.request_id)),
            "trace_id": sanitize_text(getattr(record, "trace_id", context.trace_id)),
            "user_id": sanitize_text(getattr(record, "user_id", context.user_id)),
            "org_id": sanitize_text(getattr(record, "org_id", context.org_id)),
            "agent_type": sanitize_text(getattr(record, "agent_type", context.agent_type)),
            "route": sanitize_text(getattr(record, "route", context.route)),
            "stage": sanitize_text(getattr(record, "stage", context.stage)),
            "span_id": sanitize_text(getattr(record, "span_id", context.span_id)),
            "session_id": sanitize_text(
                getattr(record, "session_id", context.session_id)
            ),
            "run_id": sanitize_text(getattr(record, "run_id", context.run_id)),
        }
        if record.exc_info:
            payload["exception_type"] = getattr(record.exc_info[0], "__name__", "Exception")
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def configure_logging(settings: Any) -> None:
    """为应用与 uvicorn 错误日志安装脱敏格式器。"""
    formatter = JsonContextFormatter()
    for logger_name in ("uvicorn.error", "app"):
        logger = logging.getLogger(logger_name)
        handlers = list(logger.handlers)
        if not handlers:
            handlers = [logging.StreamHandler()]
        for handler in handlers:
            if getattr(handler, "_risk_sanitized", False):
                continue
            handler.setFormatter(formatter)
            handler.addFilter(ContextLogFilter())
            handler._risk_sanitized = True  # type: ignore[attr-defined]
            if handler not in logger.handlers:
                logger.addHandler(handler)
        logger.propagate = False
    if bool(getattr(settings, "log_json", False)):
        return


__all__ = [
    "ContextLogFilter",
    "JsonContextFormatter",
    "configure_logging",
    "sanitize_text",
]
