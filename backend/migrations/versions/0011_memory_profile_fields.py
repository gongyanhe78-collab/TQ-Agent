"""长期记忆画像结构化字段与提取游标（阶段：长期记忆画像结构化提取与存储合并）。

说明：
1. memory_items 增加 category / field_key / field_value / summary / extraction_mode，
   使 memory_items 成为唯一的长期记忆/画像事实表（user_profiles 保留但不再读写）。
2. 存量行回填为 legacy：category=memory_type、field_key=memory_type、
   field_value=content、summary=content、extraction_mode='legacy'。
3. 同一用户同一 field_key 的存量重复 active/candidate 行只保留最新一条用纯 key，
   其余加 memory_id 后缀，保证可建立部分唯一索引（重复偏好不再堆积）。
4. 建 profile_extraction_cursors 提取游标表与 (user_id, category, field_key) 索引。
5. 部分唯一索引 uq_memory_items_user_key：同一用户同一 (category, field_key)
   同时最多一条 active/candidate 未删除行（NULL key 在 PG 视为互不相同）。
"""

from alembic import op

revision = "0011_memory_profile_fields"
down_revision = "0010_ab_b_version"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """加列、回填 legacy、去重存量重复 key、建索引与游标表。"""
    op.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS category VARCHAR(32)")
    op.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS field_key VARCHAR(64)")
    op.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS field_value TEXT")
    op.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS summary TEXT")
    op.execute("ALTER TABLE memory_items ADD COLUMN IF NOT EXISTS extraction_mode VARCHAR(16)")
    # 存量回填：只处理尚未标记来源的行（幂等）。
    op.execute(
        "UPDATE memory_items "
        "SET category = memory_type, field_key = memory_type, field_value = content, "
        "extraction_mode = 'legacy', summary = content "
        "WHERE extraction_mode IS NULL"
    )
    # 存量重复 key 去重：仅保留每个 (user_id, field_key) 最新一条用纯 key，
    # 其余加 memory_id 后缀，避免唯一索引建立失败。
    op.execute(
        "UPDATE memory_items m "
        "SET field_key = m.field_key || '#' || substr(m.memory_id, 8) "
        "FROM ("
        "  SELECT memory_id, row_number() OVER ("
        "    PARTITION BY user_id, field_key "
        "    ORDER BY updated_at DESC, memory_id DESC"
        "  ) AS rn FROM memory_items "
        "  WHERE status IN ('active', 'candidate') AND deleted_at IS NULL"
        ") ranked "
        "WHERE m.memory_id = ranked.memory_id AND ranked.rn > 1 "
        "AND m.status IN ('active', 'candidate') AND m.deleted_at IS NULL"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_items_user_key "
        "ON memory_items (user_id, category, field_key)"
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_items_user_key "
        "ON memory_items (user_id, category, field_key) "
        "WHERE status IN ('active', 'candidate') AND deleted_at IS NULL"
    )
    op.execute(
        "CREATE TABLE IF NOT EXISTS profile_extraction_cursors ("
        "  session_id VARCHAR(36) PRIMARY KEY,"
        "  user_id VARCHAR(36) NOT NULL,"
        "  last_message_id INTEGER NOT NULL DEFAULT 0,"
        "  status VARCHAR(16) NOT NULL DEFAULT 'idle',"
        "  extracted_at TIMESTAMPTZ,"
        "  updated_at TIMESTAMPTZ DEFAULT now()"
        ")"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_profile_cursors_user "
        "ON profile_extraction_cursors (user_id)"
    )


def downgrade() -> None:
    """回滚：删除索引/游标表/新增列（user_profiles 未动）。"""
    op.execute("DROP INDEX IF EXISTS uq_memory_items_user_key")
    op.execute("DROP INDEX IF EXISTS idx_memory_items_user_key")
    op.execute("DROP TABLE IF EXISTS profile_extraction_cursors")
    op.execute("ALTER TABLE memory_items DROP COLUMN IF EXISTS category")
    op.execute("ALTER TABLE memory_items DROP COLUMN IF EXISTS field_key")
    op.execute("ALTER TABLE memory_items DROP COLUMN IF EXISTS field_value")
    op.execute("ALTER TABLE memory_items DROP COLUMN IF EXISTS summary")
    op.execute("ALTER TABLE memory_items DROP COLUMN IF EXISTS extraction_mode")
