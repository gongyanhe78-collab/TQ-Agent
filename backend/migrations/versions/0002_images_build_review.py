"""创建图片、图片-灾种、快照、构建任务与人工复核表。"""

from alembic import op

revision = "0002_images_build_review"
down_revision = "0001_core_schema"
branch_labels = None
depends_on = None


ARTIFACT_UPGRADE_SQL = """
CREATE TABLE IF NOT EXISTS image_metadata (
    image_id UUID PRIMARY KEY,
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    chunk_id UUID REFERENCES text_chunk(chunk_id) ON DELETE SET NULL,
    image_type VARCHAR(32) NOT NULL,
    minio_bucket VARCHAR(64) NOT NULL,
    minio_object VARCHAR(512) NOT NULL,
    caption VARCHAR(1024),
    source_pdf VARCHAR(255),
    source_page INTEGER,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS image_disaster (
    image_id UUID REFERENCES image_metadata(image_id) ON DELETE CASCADE,
    disaster_id SMALLINT REFERENCES disaster_type(disaster_id) ON DELETE CASCADE,
    PRIMARY KEY (image_id, disaster_id)
);

CREATE TABLE IF NOT EXISTS snapshot (
    snapshot_id UUID PRIMARY KEY,
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    snapshot_type VARCHAR(16) NOT NULL,
    minio_bucket VARCHAR(64) NOT NULL,
    minio_object VARCHAR(512) NOT NULL,
    meta JSONB,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS build_task (
    task_id UUID PRIMARY KEY,
    source_pdf VARCHAR(255) NOT NULL,
    status VARCHAR(16) NOT NULL,
    case_count INTEGER,
    error TEXT,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS metric_review (
    review_id UUID PRIMARY KEY,
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    metric_code VARCHAR(64) NOT NULL,
    extracted JSONB NOT NULL,
    golden_hint JSONB,
    status VARCHAR(16) NOT NULL DEFAULT 'pending',
    reviewed_by VARCHAR(64),
    reviewed_at TIMESTAMPTZ,
    comment TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_image_metadata_case ON image_metadata (case_id);
CREATE INDEX IF NOT EXISTS idx_image_disaster_disaster ON image_disaster (disaster_id);
CREATE INDEX IF NOT EXISTS idx_build_task_status ON build_task (status);
CREATE INDEX IF NOT EXISTS idx_metric_review_status ON metric_review (status);
"""


ARTIFACT_DOWNGRADE_SQL = """
DROP TABLE IF EXISTS metric_review;
DROP TABLE IF EXISTS build_task;
DROP TABLE IF EXISTS snapshot;
DROP TABLE IF EXISTS image_disaster;
DROP TABLE IF EXISTS image_metadata;
"""


def upgrade() -> None:
    """执行图片与构建相关表迁移。"""
    op.execute(ARTIFACT_UPGRADE_SQL)


def downgrade() -> None:
    """回滚图片与构建相关表迁移。"""
    op.execute(ARTIFACT_DOWNGRADE_SQL)
