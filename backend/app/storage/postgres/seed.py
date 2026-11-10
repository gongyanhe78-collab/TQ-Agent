"""PostgreSQL 字典种子数据：灾种、区域与指标定义。"""

from __future__ import annotations

import psycopg

from app.core.config import Settings
from app.domain.taxonomy import (
    AREA_ALIASES,
    DISASTER_FAMILY,
    METRIC_DEFINITIONS,
    PROVINCE_ALIASES,
    SHANXI_CITIES,
    STANDARD_DISASTER_TYPES,
)

# 将区域别名指向同一个规范区域，避免“晋北 / 山西北部 / 北部”生成三份区域。
_AREA_CANONICAL_NAMES: dict[tuple[str, ...], str] = {
    ("大同", "朔州", "忻州"): "晋北",
    ("太原", "阳泉", "晋中", "吕梁"): "山西中部",
    ("长治", "晋城", "临汾", "运城"): "晋南",
    ("大同", "忻州", "阳泉", "晋中", "长治", "晋城"): "山西东部",
    ("朔州", "忻州", "吕梁", "临汾", "运城"): "山西西部",
    ("忻州", "吕梁", "临汾"): "吕梁山区",
    ("大同", "忻州", "阳泉"): "东北部",
    ("大同", "朔州", "忻州", "吕梁"): "西北部",
    ("长治", "晋城"): "东南部",
    ("临汾", "运城"): "西南部",
}


def seed_taxonomy(settings: Settings) -> dict:
    """幂等写入灾种、灾种家族、区域、区域别名与指标定义。

    参数说明：
        settings: 项目配置。
    返回：
        各类字典的数据库实际数量与 status。
    """
    with psycopg.connect(settings.postgres_dsn) as connection:
        with connection.cursor() as cursor:
            _seed_disasters(cursor)
            _seed_regions(cursor)
            _seed_metrics(cursor)
            counts = {
                "status": "ok",
                "disaster_types": _count(cursor, "disaster_type"),
                "disaster_family": _count(cursor, "disaster_family"),
                "regions": _count(cursor, "region"),
                "region_aliases": _count(cursor, "region_alias"),
                "metric_definitions": _count(cursor, "metric_definition"),
            }
    return counts


def _seed_disasters(cursor) -> None:
    """写入标准灾种与家族成员关系。"""
    for code in STANDARD_DISASTER_TYPES:
        cursor.execute(
            """
            INSERT INTO disaster_type (code, name, family_group, is_standard)
            VALUES (%s, %s, %s, TRUE)
            ON CONFLICT (code) DO UPDATE
            SET name = EXCLUDED.name,
                family_group = EXCLUDED.family_group,
                is_standard = EXCLUDED.is_standard
            """,
            (code, code, code),
        )
    for parent_code, members in DISASTER_FAMILY.items():
        for member_code in members:
            cursor.execute(
                """
                INSERT INTO disaster_family (parent_code, member_code)
                VALUES (%s, %s)
                ON CONFLICT (parent_code, member_code) DO NOTHING
                """,
                (parent_code, member_code),
            )


def _seed_regions(cursor) -> None:
    """写入 11 个地市、省级区域、规范区域及其别名。"""
    province_code = "province:山西"
    province_id = _upsert_region(
        cursor,
        province_code,
        "山西",
        "province",
        None,
    )
    for city in SHANXI_CITIES:
        _upsert_region(cursor, f"city:{city}", city, "city", province_code)

    for members, canonical_name in _AREA_CANONICAL_NAMES.items():
        _upsert_region(
            cursor,
            f"area:{canonical_name}",
            canonical_name,
            "area",
            province_code,
        )

    for alias in PROVINCE_ALIASES:
        _upsert_alias(cursor, alias, province_id, "山西", 100)
    for city in SHANXI_CITIES:
        cursor.execute("SELECT region_id FROM region WHERE code = %s", (f"city:{city}",))
        _upsert_alias(cursor, city, cursor.fetchone()[0], city, 10)
    for alias, members in AREA_ALIASES.items():
        canonical_name = _AREA_CANONICAL_NAMES[members]
        cursor.execute(
            "SELECT region_id FROM region WHERE code = %s",
            (f"area:{canonical_name}",),
        )
        _upsert_alias(cursor, alias, cursor.fetchone()[0], canonical_name, 50)


def _seed_metrics(cursor) -> None:
    """写入指标定义字典。"""
    for code, definition in METRIC_DEFINITIONS.items():
        name, category, unit, value_type = definition
        cursor.execute(
            """
            INSERT INTO metric_definition
                (code, name, category, unit, value_type, description)
            VALUES (%s, %s, %s, %s, %s, NULL)
            ON CONFLICT (code) DO UPDATE
            SET name = EXCLUDED.name,
                category = EXCLUDED.category,
                unit = EXCLUDED.unit,
                value_type = EXCLUDED.value_type
            """,
            (code, name, category, unit, value_type),
        )


def _upsert_region(
    cursor,
    code: str,
    name: str,
    region_type: str,
    parent_code: str | None,
) -> int:
    """写入区域并返回 region_id。"""
    cursor.execute(
        """
        INSERT INTO region (code, name, region_type, parent_code)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (code) DO UPDATE
        SET name = EXCLUDED.name,
            region_type = EXCLUDED.region_type,
            parent_code = EXCLUDED.parent_code
        RETURNING region_id
        """,
        (code, name, region_type, parent_code),
    )
    return cursor.fetchone()[0]


def _upsert_alias(
    cursor,
    alias: str,
    region_id: int,
    canonical_name: str,
    priority: int,
) -> None:
    """写区域别名并指向规范区域。"""
    cursor.execute(
        """
        INSERT INTO region_alias (alias, region_id, canonical_name, priority)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (alias) DO UPDATE
        SET region_id = EXCLUDED.region_id,
            canonical_name = EXCLUDED.canonical_name,
            priority = EXCLUDED.priority
        """,
        (alias, region_id, canonical_name, priority),
    )


def _count(cursor, table_name: str) -> int:
    """统计业务表行数；表名仅来自内部白名单常量。"""
    cursor.execute(f"SELECT count(*) FROM {table_name}")
    return int(cursor.fetchone()[0])
