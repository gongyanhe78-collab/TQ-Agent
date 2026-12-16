"""评测运行记录表 eval_runs（评测流程容器化与评测数据落库，阶段A）。

说明：
1. 建 eval_runs 表：单次评测运行（黄金评测/冒烟/历史导入）统一落库，
   summary 与 report 用 JSONB 保存，gate_passed 记录门禁结果。
2. 索引：recorded_at DESC（趋势页排序）、dataset_version、mode。
3. 不删除任何既有表/列；docs/evals/trends/*.jsonl 保留为归档。
"""

from alembic import op

revision = "0012_eval_runs"
down_revision = "0011_memory_profile_fields"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """建 eval_runs 表与索引。"""
    op.execute(
        "CREATE TABLE IF NOT EXISTS eval_runs ("
        " id BIGSERIAL PRIMARY KEY,"
        " recorded_at TIMESTAMPTZ NOT NULL,"
        " started_at TIMESTAMPTZ,"
        " ended_at TIMESTAMPTZ,"
        " dataset_version VARCHAR(64) NOT NULL,"
        " dataset_sha256 VARCHAR(64),"
        " git_commit VARCHAR(40),"
        " real_model BOOLEAN,"
        " mode VARCHAR(16),"
        " summary JSONB,"
        " failure_count INTEGER,"
        " gate_passed BOOLEAN,"
        " report JSONB,"
        " report_json_path VARCHAR(512),"
        " report_md_path VARCHAR(512),"
        " created_at TIMESTAMPTZ DEFAULT now()"
        ")"
    )
    op.execute("CREATE INDEX IF NOT EXISTS idx_eval_runs_recorded_at ON eval_runs (recorded_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_eval_runs_dataset_version ON eval_runs (dataset_version)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_eval_runs_mode ON eval_runs (mode)")


def downgrade() -> None:
    """回滚：删除 eval_runs 表。"""
    op.execute("DROP TABLE IF EXISTS eval_runs")