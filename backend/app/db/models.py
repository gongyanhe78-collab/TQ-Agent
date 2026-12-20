"""账号、会话、消息、运行记录与记忆的 SQLAlchemy ORM 模型。

所有时间字段统一使用带时区的 DateTime；JSON 字段通过 json_type() 兼容
PostgreSQL JSONB 与测试 SQLite JSON。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, json_type, utc_now


class User(Base):
    """本地账号及其角色、状态；password_hash 只存 argon2id 哈希串。"""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(16), default="user", index=True)
    status: Mapped[str] = mapped_column(String(16), default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class RefreshToken(Base):
    """不可逆保存的刷新令牌及令牌族状态（只存 SHA-256 哈希）。"""

    __tablename__ = "refresh_tokens"

    token_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    family_id: Mapped[str] = mapped_column(String(36), index=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class UserProfile(Base):
    """结构化用户画像：长期记忆的用户偏好权威事实。"""

    __tablename__ = "user_profiles"

    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        primary_key=True,
    )
    display_name: Mapped[str] = mapped_column(String(120), default="")
    preferences: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    profile_version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ChatSession(Base):
    """归属于单一用户的聊天会话。"""

    __tablename__ = "sessions"
    __table_args__ = (
        Index("idx_sessions_user_updated", "user_id", "updated_at"),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    title: Mapped[str] = mapped_column(String(200), default="新会话")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Message(Base):
    """会话内的权威历史消息（完整留库，不压缩；压缩只发生在派生记忆层）。"""

    __tablename__ = "messages"
    __table_args__ = (
        Index("idx_messages_session_id", "session_id", "message_id"),
    )

    message_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    message_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", json_type(), default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AgentRun(Base):
    """Agent 运行审计、证据和 Trace 关联（trace_id 对齐 Langfuse）。"""

    __tablename__ = "agent_runs"
    __table_args__ = (
        Index("idx_agent_runs_session_created", "session_id", "created_at"),
        Index("idx_agent_runs_trace", "trace_id"),
    )

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    agent_type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(24))
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text, default="")
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    evidence: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    run_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", json_type(), default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class SessionAgentState(Base):
    """每种 Agent 在一个会话内的可恢复状态（短期记忆权威状态）。"""

    __tablename__ = "session_agent_states"

    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        primary_key=True,
    )
    agent_type: Mapped[str] = mapped_column(String(64), primary_key=True)
    state: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MemoryItem(Base):
    """可审计、可删除的长期记忆事实（软删除，PG 权威）。"""

    __tablename__ = "memory_items"
    __table_args__ = (
        Index("idx_memory_items_user_status", "user_id", "status"),
        Index("idx_memory_items_user_key", "user_id", "category", "field_key"),
    )

    memory_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    memory_type: Mapped[str] = mapped_column(String(32))
    content: Mapped[str] = mapped_column(Text)
    # 结构化画像字段（阶段：长期记忆画像结构化提取与存储合并）：
    # category 画像类别（preference/region/disaster/habit/style/identity/other）；
    # field_key 结构化键（关注灾种/关注区域/分析习惯/回复格式/汇报风格/单位/身份/其他）；
    # field_value 结构化值；summary 一句话可读摘要（Milvus 与弹窗展示用）；
    # extraction_mode 来源（llm/rule/legacy/manual）。
    category: Mapped[str | None] = mapped_column(String(32), nullable=True)
    field_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    field_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_mode: Mapped[str | None] = mapped_column(String(16), nullable=True)

    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    sensitivity: Mapped[str] = mapped_column(String(16), default="normal")
    status: Mapped[str] = mapped_column(String(16), default="candidate")
    source_session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    source_message_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    memory_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", json_type(), default=dict)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)



class ProfileExtractionCursor(Base):
    """长期画像提取游标：按会话记录已提取到的最大消息编号（幂等关键）。

    参数说明：
        session_id: 会话编号（主键）。
        user_id: 会话所属用户编号（画像写入归属）。
        last_message_id: 该会话已提取到的最大 message_id（增量提取游标）。
        status: idle / running / ok / failed（防重入与失败重试标识）。
        extracted_at: 最近一次成功提取时间。
        updated_at: 游标更新时间。
    """

    __tablename__ = "profile_extraction_cursors"
    __table_args__ = (
        Index("ix_profile_cursors_user", "user_id"),
    )

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        index=True,
    )
    last_message_id: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="idle")
    extracted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MessageFeedback(Base):
    """客户端对单条助手消息的互斥反馈（点赞/需要改进），按客户端幂等保存。

    参数说明：
        session_id: 所属会话编号；删除会话时随会话级联删除。
        message_id: 目标消息编号（不建外键，避免消息删除阻塞反馈清理）。
        client_id: 浏览器端生成的稳定客户端编号，同一客户端对同一消息只保留一条反馈。
        rating: love / needs_improvement / none 三态互斥。
        reason: 需要改进时保存的原因说明（其余状态为空）。
    """

    __tablename__ = "message_feedback"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "message_id", "client_id",
            name="uq_message_feedback_client",
        ),
    )

    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        primary_key=True,
    )
    message_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    rating: Mapped[str] = mapped_column(String(24))
    reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class SessionFeedbackGuidance(Base):
    """会话级临时反馈要求：把用户反馈归一化为可注入后续回答的低权限上下文。

    与长期记忆分离，不进入用户画像；会话内只保留最近若干条有效要求，
    防止 Prompt 无限增长。source_message_id 定位触发反馈的助手消息。
    """

    __tablename__ = "session_feedback_guidance"
    __table_args__ = (
        UniqueConstraint(
            "session_id", "source_message_id", "client_id",
            name="uq_feedback_guidance_source",
        ),
        Index("idx_feedback_guidance_session", "session_id", "status", "updated_at"),
    )

    guidance_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    source_message_id: Mapped[int] = mapped_column(Integer)
    client_id: Mapped[str] = mapped_column(String(64))
    raw_feedback: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(24), default="pending")
    guidance_prompt: Mapped[str] = mapped_column(Text, default="")
    guidance_type: Mapped[list[Any]] = mapped_column(json_type(), default=list)
    requested_dimensions: Mapped[list[Any]] = mapped_column(json_type(), default=list)
    needs_same_scope_retrieval: Mapped[bool] = mapped_column(Boolean, default=False)
    scope_change: Mapped[bool] = mapped_column(Boolean, default=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MessageIssueReport(Base):
    """问题上报留痕：记录用户对某条回答的问题分类与说明，不混入聊天上下文。"""

    __tablename__ = "message_issue_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    message_id: Mapped[int] = mapped_column(Integer)
    client_id: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(32))
    description: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)






class PromptTemplate(Base):
    """Prompt 版本库：每个 name 可有多版本，同时只启用一个版本（可 A/B）。

    参数说明：
        name: 模板名（如 supervisor.main / subagent.pg / intent.route）。
        version: 版本号（从 1 递增，name+version 唯一）。
        content: 模板正文（可含 {placeholder} 占位符）。
        params: 渲染变量示例/默认值。
        enabled: 当前启用版本标记（每个 name 同时只有一个）。
        ab_split: A/B 时 B 版流量比例（0~1），NULL 表示全量 A。
        ab_b_version: A/B 时 B 桶流量使用的版本号；NULL 表示未启用 A/B。
        created_by: 创建者用户编号（可为空）。
    """

    __tablename__ = "prompt_templates"
    __table_args__ = (
        UniqueConstraint("name", "version", name="uq_prompt_name_version"),
        Index("idx_prompt_name_enabled", "name", "enabled"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), index=True)
    version: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    params: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    ab_split: Mapped[float | None] = mapped_column(Float, nullable=True)
    ab_b_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AuditLog(Base):
    """关键操作审计日志：登录/登出/注册/角色变更/记忆治理等。

    user_id 可为空（用户删除后审计仍保留）；detail 存结构化变更信息。
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_logs_user_created", "user_id", "created_at"),
        Index("idx_audit_logs_action", "action"),
    )

    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("users.user_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(64))
    target_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    detail: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class SharedMessageSnapshot(Base):
    """公开共享快照：只保存可见问题与回答，不含证据、审计和本地路径。

    token 即访问凭证；expires_at 为空表示永久有效，revoked_at 非空表示已撤销。
    """

    __tablename__ = "shared_message_snapshots"

    token: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        index=True,
    )
    message_id: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200), default="")
    question: Mapped[str] = mapped_column(Text, default="")
    answer: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AppConfig(Base):
    """动态配置项（阶段8：灰度发布）：key-value + 灰度规则。

    说明：rule 为 JSONB，结构为
    {default_value, variants:[{value, weight, user_group, conditions}], enabled}；
    version 每次更新自增，用于 Langfuse/Grafana 按 config_version 对比效果。
    """

    __tablename__ = "app_configs"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    rule: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    version: Mapped[int] = mapped_column(Integer, default=1)
    updated_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class EvalRun(Base):
    """单次评测运行记录（黄金评测/冒烟/历史导入统一落库）。

    参数说明：
        recorded_at: 前端时间轴字段，等于 ended_at（兼容旧 JSONL 趋势行）。
        summary: 汇总指标字典（route_accuracy/case_hit_rate/.../ragas_*）。
        report: 完整报告（results + failures 明细），便于后续评测详情页。
        gate_passed: --gate 门禁是否全部达标；未跑门禁为 NULL。
        mode: golden / runtime-smoke / imported。
    """

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dataset_version: Mapped[str] = mapped_column(String(64), index=True)
    dataset_sha256: Mapped[str] = mapped_column(String(64), default="")
    git_commit: Mapped[str] = mapped_column(String(40), default="unknown")
    real_model: Mapped[bool] = mapped_column(Boolean, default=False)
    mode: Mapped[str] = mapped_column(String(16), index=True, default="golden")
    summary: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    failure_count: Mapped[int] = mapped_column(Integer, default=0)
    gate_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    report: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    report_json_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    report_md_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ModelUsageEvent(Base):
    """T08 模型调用用量明细：真实 usage 或估算，供成本聚合与配额运营。

    参数说明：
        token_source: provider（模型返回真实 usage）/ estimate（字符估算）/
            unknown（无任何来源）。
        estimated_cost: 按定价配置估算的费用（元）。
    """

    __tablename__ = "model_usage_events"
    __table_args__ = (
        Index("idx_model_usage_user_created", "user_id", "created_at"),
        Index("idx_model_usage_trace", "trace_id"),
        Index("idx_model_usage_model_created", "model", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(36), unique=True)
    user_id: Mapped[str] = mapped_column(String(36), index=True)
    org_id: Mapped[str] = mapped_column(String(64), default="default", index=True)
    session_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model: Mapped[str] = mapped_column(String(128))
    kind: Mapped[str] = mapped_column(String(32), index=True)
    token_source: Mapped[str] = mapped_column(String(16), index=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost: Mapped[float] = mapped_column(Float, default=0.0)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="success")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class CostQuotaAlert(Base):
    """T08 配额阈值告警：80%/100% 触发时留痕，供管理员成本看板展示。"""

    __tablename__ = "cost_quota_alerts"
    __table_args__ = (
        Index("idx_cost_quota_alerts_created", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[str] = mapped_column(String(36), unique=True)
    user_id: Mapped[str | None] = mapped_column(String(36), nullable=True, index=True)
    threshold: Mapped[int] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(32))
    used_tokens: Mapped[int] = mapped_column(Integer, default=0)
    daily_quota: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[dict[str, Any]] = mapped_column(json_type(), default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
