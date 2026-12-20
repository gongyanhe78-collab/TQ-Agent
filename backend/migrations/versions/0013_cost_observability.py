"""T08 成本与配额可观测：用量明细表与配额阈值告警表。

说明：
1. 建 model_usage_events 表：每次模型调用一条明细（真实 usage 或估算），
   estimated_cost 按定价配置估算费用，供用户额度卡片与管理成本看板聚合。
2. 建 cost_quota_alerts 表：80%/100% 配额阈值触发时留痕。
3. 索引：user_id+created_at（用户聚合）、trace_id（全链路关联）、
   model+created_at（按模型成本分析）、token_source（来源分布）。
4. 兼容既有表：只新建，不修改已有表结构。
"""

from alembic import op

revision = "0013_cost_observability"
down_revision = "0012_eval_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """建用量明细表与配额告警表。"""
    op.execute(
        "CREATE TABLE IF NOT EXISTS model_usage_events ("
        " id BIGSERIAL PRIMARY KEY,"
        " event_id VARCHAR(36) NOT NULL UNIQUE,"
        " user_id VARCHAR(36) NOT NULL,"
        " org_id VARCHAR(64) DEFAULT 'default',"
        " session_id VARCHAR(36),"
        " run_id VARCHAR(64),"
        " trace_id VARCHAR(64),"
        " request_id VARCHAR(64),"
        " model VARCHAR(128) NOT NULL,"
        " kind VARCHAR(32) NOT NULL,"
        " token_source VARCHAR(16) NOT NULL,"
        " input_tokens INTEGER DEFAULT 0,"
        " output_tokens INTEGER DEFAULT 0,"
        " estimated_cost DOUBLE PRECISION DEFAULT 0,"
        " duration_seconds DOUBLE PRECISION DEFAULT 0,"
        " status VARCHAR(16) DEFAULT 'success',"
        " created_at TIMESTAMPTZ DEFAULT now()"
        ")"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_model_usage_user_created ON model_usage_events (user_id, created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_model_usage_trace ON model_usage_events (trace_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_model_usage_model_created ON model_usage_events (model, created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_model_usage_kind ON model_usage_events (kind)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_model_usage_source ON model_usage_events (token_source)")

    op.execute(
        "CREATE TABLE IF NOT EXISTS cost_quota_alerts ("
        " id BIGSERIAL PRIMARY KEY,"
        " alert_id VARCHAR(36) NOT NULL UNIQUE,"
        " user_id VARCHAR(36),"
        " threshold INTEGER NOT NULL,"
        " action VARCHAR(32) NOT NULL,"
        " used_tokens INTEGER DEFAULT 0,"
        " daily_quota INTEGER DEFAULT 0,"
        " detail JSONB,"
        " created_at TIMESTAMPTZ DEFAULT now()"
        ")"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_cost_quota_alerts_created ON cost_quota_alerts (created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_cost_quota_alerts_user ON cost_quota_alerts (user_id)")


def downgrade() -> None:
    """回滚：删除两张成本表。"""
    op.execute("DROP TABLE IF EXISTS cost_quota_alerts")
    op.execute("DROP TABLE IF EXISTS model_usage_events")
