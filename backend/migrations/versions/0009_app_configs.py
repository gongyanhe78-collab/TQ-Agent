"""动态配置表（阶段8：灰度发布）。

说明：app_configs 以 key 为主键；rule 存 JSONB 灰度规则
{default_value, variants:[{value, weight, user_group, conditions}], enabled}；
version 每次更新自增，供 Langfuse/Grafana 按 config_version 对比效果。
"""

from alembic import op

revision = "0009_app_configs"
down_revision = "0008_prompt_templates"
branch_labels = None
depends_on = None


APP_CONFIGS_SQL = """
CREATE TABLE IF NOT EXISTS app_configs (
    key VARCHAR(128) PRIMARY KEY,
    rule JSONB NOT NULL DEFAULT '{}'::jsonb,
    version INTEGER NOT NULL DEFAULT 1,
    updated_by VARCHAR(64),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


def upgrade() -> None:
    """创建 app_configs 表。"""
    op.execute(APP_CONFIGS_SQL)


def downgrade() -> None:
    """回滚：删除 app_configs 表。"""
    op.execute("DROP TABLE IF EXISTS app_configs")