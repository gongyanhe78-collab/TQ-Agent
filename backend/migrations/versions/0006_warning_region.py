"""预警区域物化表：把预警区域原文解析为 (warning_id, region_id) 关联。

背景：warning.area_text 只有原文，按市过滤/热力图/矩阵需要结构化后的市集合；
物化 warning_region 后查询快且可人工校对。首期由重建脚本全量重算，
后续可在 insert_warnings 后增量补写。
"""

from alembic import op

revision = "0006_warning_region"
down_revision = "0005_warning_phase"
branch_labels = None
depends_on = None


WARNING_REGION_SQL = """
CREATE TABLE IF NOT EXISTS warning_region (
    warning_id UUID REFERENCES warning(warning_id) ON DELETE CASCADE,
    region_id SMALLINT REFERENCES region(region_id),
    scope VARCHAR(16) DEFAULT 'partial',
    source_text VARCHAR(512),
    PRIMARY KEY (warning_id, region_id)
);
CREATE INDEX IF NOT EXISTS idx_warning_region_region ON warning_region (region_id);
"""


def upgrade() -> None:
    """创建 warning_region 表与区域索引。"""
    op.execute(WARNING_REGION_SQL)


def downgrade() -> None:
    """回滚：删除 warning_region 表。"""
    op.execute("DROP TABLE IF EXISTS warning_region")
