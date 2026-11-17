"""创建消息级操作事实表：反馈、临时反馈要求、问题上报与共享快照。

与 ORM 模型（app/db/models.py）保持一致；所有表按 session_id 级联删除，
保证删除会话时自动清理反馈、上报与共享快照。
"""

from alembic import op

revision = "0004_message_actions"
down_revision = "0003_auth_sessions_memory"
branch_labels = None
depends_on = None


MESSAGE_ACTIONS_SQL = """
CREATE TABLE IF NOT EXISTS message_feedback (
    session_id VARCHAR(36) NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    message_id INTEGER NOT NULL,
    client_id VARCHAR(64) NOT NULL,
    rating VARCHAR(24) NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (session_id, message_id, client_id)
);

CREATE TABLE IF NOT EXISTS session_feedback_guidance (
    guidance_id VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    source_message_id INTEGER NOT NULL,
    client_id VARCHAR(64) NOT NULL,
    raw_feedback TEXT NOT NULL DEFAULT '',
    status VARCHAR(24) NOT NULL DEFAULT 'pending',
    guidance_prompt TEXT NOT NULL DEFAULT '',
    guidance_type JSONB NOT NULL DEFAULT '[]'::jsonb,
    requested_dimensions JSONB NOT NULL DEFAULT '[]'::jsonb,
    needs_same_scope_retrieval BOOLEAN NOT NULL DEFAULT FALSE,
    scope_change BOOLEAN NOT NULL DEFAULT FALSE,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE (session_id, source_message_id, client_id)
);

CREATE INDEX IF NOT EXISTS idx_feedback_guidance_session
    ON session_feedback_guidance (session_id, status, updated_at);

CREATE TABLE IF NOT EXISTS message_issue_reports (
    report_id VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    message_id INTEGER NOT NULL,
    client_id VARCHAR(64) NOT NULL,
    category VARCHAR(32) NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_message_issue_reports_session_id
    ON message_issue_reports (session_id);

CREATE TABLE IF NOT EXISTS shared_message_snapshots (
    token VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL REFERENCES sessions (session_id) ON DELETE CASCADE,
    message_id INTEGER NOT NULL,
    title VARCHAR(200) NOT NULL DEFAULT '',
    question TEXT NOT NULL DEFAULT '',
    answer TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT now(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_shared_message_snapshots_session_id
    ON shared_message_snapshots (session_id);
"""


def upgrade() -> None:
    """应用消息级操作表结构变更。"""
    op.execute(MESSAGE_ACTIONS_SQL)


def downgrade() -> None:
    """回滚消息级操作表结构变更。"""
    op.execute("DROP TABLE IF EXISTS message_feedback")
    op.execute("DROP TABLE IF EXISTS session_feedback_guidance")
    op.execute("DROP TABLE IF EXISTS message_issue_reports")
    op.execute("DROP TABLE IF EXISTS shared_message_snapshots")