"""T09 全链路关联：审计日志增加 trace_id 列（对齐 Langfuse 真实 Trace ID）。

说明：
1. 给 audit_logs 增加 trace_id 列：与日志、指标、Langfuse span 用同一标识关联，
   便于任一失败请求通过 trace_id 快速归因。
2. 增加单列索引：按 trace_id 检索审计记录。
3. 兼容既有数据：只加列与索引，不修改已有字段。
"""

from alembic import op

revision = "0014_observability_correlation"
down_revision = "0013_cost_observability"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """为 audit_logs 增加 trace_id 列与索引。"""
    op.execute("ALTER TABLE audit_logs ADD COLUMN IF NOT EXISTS trace_id VARCHAR(64)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_audit_logs_trace_id ON audit_logs (trace_id)")


def downgrade() -> None:
    """回滚：删除 trace_id 列与索引。"""
    op.execute("DROP INDEX IF EXISTS idx_audit_logs_trace_id")
    op.execute("ALTER TABLE audit_logs DROP COLUMN IF EXISTS trace_id")
