"""创建核心事实表：个例、灾种、区域、指标、文本块与预警。"""

from alembic import op

revision = "0001_core_schema"
down_revision = None
branch_labels = None
depends_on = None


CORE_UPGRADE_SQL = """
CREATE TABLE IF NOT EXISTS case_record (
    case_id UUID PRIMARY KEY,
    case_code VARCHAR(32) UNIQUE NOT NULL,
    title VARCHAR(255) NOT NULL,
    source_pdf VARCHAR(255),
    source_pages VARCHAR(64),
    year SMALLINT,
    months SMALLINT[],
    start_date DATE,
    end_date DATE,
    summary TEXT,
    weather_facts TEXT,
    forecast_focus TEXT,
    circulation_desc TEXT,
    intensity_desc TEXT,
    confidence NUMERIC(3, 2) DEFAULT 1.0,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS disaster_type (
    disaster_id SMALLSERIAL PRIMARY KEY,
    code VARCHAR(32) UNIQUE NOT NULL,
    name VARCHAR(32) NOT NULL,
    family_group VARCHAR(32),
    is_standard BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS disaster_family (
    family_id SMALLSERIAL PRIMARY KEY,
    parent_code VARCHAR(32) NOT NULL,
    member_code VARCHAR(32) NOT NULL,
    UNIQUE (parent_code, member_code)
);

CREATE TABLE IF NOT EXISTS case_disaster (
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    disaster_id SMALLINT REFERENCES disaster_type(disaster_id),
    is_primary BOOLEAN DEFAULT FALSE,
    source_text VARCHAR(512),
    PRIMARY KEY (case_id, disaster_id)
);

CREATE TABLE IF NOT EXISTS region (
    region_id SMALLSERIAL PRIMARY KEY,
    code VARCHAR(32) UNIQUE NOT NULL,
    name VARCHAR(32) NOT NULL,
    region_type VARCHAR(16) NOT NULL,
    parent_code VARCHAR(32)
);

CREATE TABLE IF NOT EXISTS region_alias (
    alias_id SMALLSERIAL PRIMARY KEY,
    alias VARCHAR(32) UNIQUE NOT NULL,
    region_id SMALLINT REFERENCES region(region_id),
    canonical_name VARCHAR(32),
    priority SMALLINT DEFAULT 100
);

CREATE TABLE IF NOT EXISTS case_region (
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    region_id SMALLINT REFERENCES region(region_id),
    scope VARCHAR(16) DEFAULT 'partial',
    source_text VARCHAR(512),
    PRIMARY KEY (case_id, region_id)
);

CREATE TABLE IF NOT EXISTS metric_definition (
    metric_id SMALLSERIAL PRIMARY KEY,
    code VARCHAR(64) UNIQUE NOT NULL,
    name VARCHAR(64) NOT NULL,
    category VARCHAR(32) NOT NULL,
    unit VARCHAR(16),
    value_type VARCHAR(16) NOT NULL,
    description VARCHAR(255)
);

CREATE TABLE IF NOT EXISTS case_metric_value (
    id BIGSERIAL PRIMARY KEY,
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    metric_id SMALLINT REFERENCES metric_definition(metric_id),
    value NUMERIC,
    min_value NUMERIC,
    max_value NUMERIC,
    scale VARCHAR(16),
    threshold NUMERIC,
    stat_count INTEGER,
    location VARCHAR(64),
    occurred_on DATE,
    stat_scope VARCHAR(32),
    source_text TEXT
);

CREATE TABLE IF NOT EXISTS text_chunk (
    chunk_id UUID PRIMARY KEY,
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    chunk_type VARCHAR(16) NOT NULL,
    title VARCHAR(512) NOT NULL,
    seq INTEGER NOT NULL,
    content TEXT NOT NULL,
    char_count INTEGER,
    UNIQUE (case_id, chunk_type, seq)
);

CREATE TABLE IF NOT EXISTS warning (
    warning_id UUID PRIMARY KEY,
    issue_time TIMESTAMP NOT NULL,
    warning_type VARCHAR(32) NOT NULL,
    level VARCHAR(8) NOT NULL,
    variant VARCHAR(32),
    area_text VARCHAR(512),
    content TEXT,
    source_pdf VARCHAR(255),
    month_report VARCHAR(32),
    is_attached BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS case_warning (
    case_id UUID REFERENCES case_record(case_id) ON DELETE CASCADE,
    warning_id UUID REFERENCES warning(warning_id) ON DELETE CASCADE,
    relation VARCHAR(16) NOT NULL,
    confidence NUMERIC(3, 2),
    PRIMARY KEY (case_id, warning_id)
);

CREATE INDEX IF NOT EXISTS idx_case_metric_case ON case_metric_value (case_id);
CREATE INDEX IF NOT EXISTS idx_case_metric_definition ON case_metric_value (metric_id);
CREATE INDEX IF NOT EXISTS idx_text_chunk_case ON text_chunk (case_id);
CREATE INDEX IF NOT EXISTS idx_warning_issue_time ON warning (issue_time);
"""


CORE_DOWNGRADE_SQL = """
DROP TABLE IF EXISTS case_warning;
DROP TABLE IF EXISTS warning;
DROP TABLE IF EXISTS text_chunk;
DROP TABLE IF EXISTS case_metric_value;
DROP TABLE IF EXISTS metric_definition;
DROP TABLE IF EXISTS case_region;
DROP TABLE IF EXISTS region_alias;
DROP TABLE IF EXISTS region;
DROP TABLE IF EXISTS case_disaster;
DROP TABLE IF EXISTS disaster_family;
DROP TABLE IF EXISTS disaster_type;
DROP TABLE IF EXISTS case_record;
"""


def upgrade() -> None:
    """执行核心表迁移。"""
    op.execute(CORE_UPGRADE_SQL)


def downgrade() -> None:
    """回滚核心表迁移。"""
    op.execute(CORE_DOWNGRADE_SQL)
