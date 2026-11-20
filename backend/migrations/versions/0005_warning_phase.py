"""为 case_warning 增加三阶段划分字段 phase（prior/during/post/monthly）。

背景：预警与个例的关联需要区分灾前/灾中/灾后，且超窗预警不关联；
phase 与 relation（关联方式）是两个独立维度。历史数据默认 monthly（月度兜底），
全量重建后由预警解析链路按时间窗回填。
"""

from alembic import op

revision = "0005_warning_phase"
down_revision = "0004_message_actions"
branch_labels = None
depends_on = None


WARNING_PHASE_SQL = """
ALTER TABLE case_warning ADD COLUMN IF NOT EXISTS phase VARCHAR(16) NOT NULL DEFAULT 'monthly';
CREATE INDEX IF NOT EXISTS idx_case_warning_phase ON case_warning (phase);
"""


def upgrade() -> None:
    """应用 case_warning.phase 列与索引。"""
    op.execute(WARNING_PHASE_SQL)


def downgrade() -> None:
    """回滚：删除 phase 列（索引随列删除自动移除）。"""
    op.execute("ALTER TABLE case_warning DROP COLUMN IF EXISTS phase")