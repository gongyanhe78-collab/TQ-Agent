"""Prompt 版本库表（阶段7）。

说明：prompt_templates 每个 (name, version) 唯一；enabled 标记当前启用版本，
ab_split 表示 A/B 时 B 版流量比例（0~1），NULL 为全量 A。
"""

from alembic import op

revision = "0008_prompt_templates"
down_revision = "0007_audit_logs"
branch_labels = None
depends_on = None


PROMPT_SQL = """
CREATE TABLE IF NOT EXISTS prompt_templates (
    id BIGSERIAL PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    version INTEGER NOT NULL,
    content TEXT NOT NULL,
    params JSONB DEFAULT '{}'::jsonb,
    enabled BOOLEAN NOT NULL DEFAULT true,
    ab_split NUMERIC(5,4),
    created_by VARCHAR(36),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_prompt_name_version UNIQUE (name, version)
);
CREATE INDEX IF NOT EXISTS idx_prompt_name_enabled ON prompt_templates (name, enabled);
"""


def upgrade() -> None:
    """创建 prompt_templates 表与索引。"""
    op.execute(PROMPT_SQL)


def downgrade() -> None:
    """回滚：删除 prompt_templates 表。"""
    op.execute("DROP TABLE IF EXISTS prompt_templates")
