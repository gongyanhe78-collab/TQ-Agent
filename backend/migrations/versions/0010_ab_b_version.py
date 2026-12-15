"""Prompt A/B B 版本列（阶段7 修复：A/B 运行时接入）。

说明：prompt_templates 增加 ab_b_version（B 版流量使用的版本号），
配合 ab_split 使用；ab_split 非空且 ab_b_version 有值时，请求按
request_id 分桶，B 桶流量使用 ab_b_version 指定版本提示词。
"""

from alembic import op

revision = "0010_ab_b_version"
down_revision = "0009_app_configs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """为 prompt_templates 增加 ab_b_version 列。"""
    op.execute(
        "ALTER TABLE prompt_templates ADD COLUMN IF NOT EXISTS ab_b_version INTEGER"
    )


def downgrade() -> None:
    """回滚：删除 ab_b_version 列。"""
    op.execute("ALTER TABLE prompt_templates DROP COLUMN IF EXISTS ab_b_version")
