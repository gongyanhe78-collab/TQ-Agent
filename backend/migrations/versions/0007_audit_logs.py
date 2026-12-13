"""审计日志表：关键操作留痕（阶段4 RBAC+审计）。

说明：audit_logs.user_id 可为空（用户删除后审计仍保留），
action/target 记录操作对象，detail 存结构化变更前后信息。
"""

from alembic import op

revision = "0007_audit_logs"
down_revision = "0006_warning_region"
branch_labels = None
depends_on = None


AUDIT_LOG_SQL = """
CREATE TABLE IF NOT EXISTS audit_logs (
    audit_id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) REFERENCES users(user_id) ON DELETE SET NULL,
    action VARCHAR(64) NOT NULL,
    target_type VARCHAR(64),
    target_id VARCHAR(128),
    detail JSONB,
    request_id VARCHAR(64),
    ip VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_audit_logs_user_created ON audit_logs (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_audit_logs_action ON audit_logs (action);
"""


def upgrade() -> None:
    """创建 audit_logs 表与索引。"""
    op.execute(AUDIT_LOG_SQL)


def downgrade() -> None:
    """回滚：删除 audit_logs 表。"""
    op.execute("DROP TABLE IF EXISTS audit_logs")
