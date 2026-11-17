"""生成第二阶段 60 条黄金评测数据与 manifest。

脚本以旧版 30 条样例为基础，补齐七类分布，并为检索/RAG 样例写入真实
PostgreSQL text_chunk UUID。输出目录固定为 DEV-DOC/eval_data。
"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from evals.schemas.dataset import GoldenDataset  # noqa: E402


SOURCE = PROJECT_ROOT / "backend" / "evals" / "datasets" / "golden_v1.json"
OUTPUT_DIR = PROJECT_ROOT / "DEV-DOC" / "eval_data"
DATASET_OUTPUT = OUTPUT_DIR / "golden_v1.json"
MANIFEST_OUTPUT = OUTPUT_DIR / "golden_v1_manifest.json"


# 检索/RAG 样例的权威原文块，来自当前 PostgreSQL text_chunk 表。
CHUNK_BY_CASE_ID = {
    "golden-v1-ret-001": ["11348368-157c-441d-9660-dd511d288f16"],
    "golden-v1-ret-002": ["db80d544-978a-435c-a80e-260bca184bb7"],
    "golden-v1-ret-003": ["d1720d44-a646-4ef7-976b-9f834365c672"],
    "golden-v1-ret-004": ["e26784a9-ab67-403a-8782-8278e829bff6"],
    "golden-v1-ret-005": ["804349a7-266c-47a7-a30c-5744afd57113"],
    "golden-v1-ret-006": ["83ee7dd6-7302-4b8e-9695-859952eb5a83"],
    "golden-v1-rag-001": ["008ad765-78fc-421a-89ec-0b139de860b3"],
    "golden-v1-rag-002": ["db80d544-978a-435c-a80e-260bca184bb7"],
    "golden-v1-rag-003": ["8b127e45-0b48-4dbd-b9b4-2951e272bc58"],
    "golden-v1-rag-004": ["99c5e5a2-4c4c-4258-97ec-05b03b635fba"],
    "golden-v1-rag-005": ["71f433b5-a6e4-428a-82bb-f0e46db510a8"],
    "golden-v1-rag-006": ["22ec56ea-3bc4-49c9-b4f7-3761a4368033"],
}

# 与当前 rebuild 路由契约对齐：库内明确日期个例直接分析，不触发相似匹配；
# 统计类按当前实现进入 agent_loop；短事实问题由 structured_cases 直接命中。
ROUTE_OVERRIDES = {
    "golden-v1-route-003": "agent_loop",
    "golden-v1-route-006": "structured_cases",
    "golden-v1-ret-002": "agent_loop",
    "golden-v1-ret-007": "agent_loop",
    "golden-v1-ret-008": "structured_cases",
    "golden-v1-ret-009": "agent_loop",
    "golden-v1-ret-010": "structured_cases",
    "golden-v1-ret-011": "structured_cases",
    "golden-v1-ret-012": "structured_cases",
    "golden-v1-stat-001": "agent_loop",
    "golden-v1-stat-002": "agent_loop",
    "golden-v1-stat-003": "agent_loop",
    "golden-v1-stat-004": "agent_loop",
    "golden-v1-stat-005": "agent_loop",
    "golden-v1-stat-006": "agent_loop",
    "golden-v1-stat-007": "agent_loop",
    "golden-v1-rag-002": "hybrid",
    "golden-v1-rag-003": "hybrid",
    "golden-v1-rag-004": "hybrid",
    "golden-v1-rag-006": "hybrid",
    "golden-v1-rag-008": "structured_cases",
    "golden-v1-rag-009": "structured_cases",
    "golden-v1-rag-010": "structured_cases",
    "golden-v1-sim-001": "agent_loop",
    "golden-v1-sim-002": "agent_loop",
    "golden-v1-sim-003": "agent_loop",
    "golden-v1-sim-004": "agent_loop",
    "golden-v1-sim-006": "agent_loop",
    "golden-v1-sim-007": "agent_loop",
    "golden-v1-sim-008": "structured_cases",
}


NEW_CASES = [
    {
        "case_id": "golden-v1-route-005",
        "category": "路由",
        "question": "2025年5月19-21日山西最高气温达到多少",
        "expected_route": "structured_cases",
        "expected_case_codes": ["2025-05-04"],
        "required_facts": ["41"],
    },
    {
        "case_id": "golden-v1-route-006",
        "category": "路由",
        "question": "2025年3月14-15日暴雪过程主要影响哪些地区",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-03-02"],
        "required_facts": ["山西"],
    },
    {
        "case_id": "golden-v1-ret-007",
        "category": "检索",
        "question": "2025年3月25-28日沙尘寒潮雨雪过程的最大风速出现在哪里",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-03-03"],
        "expected_chunk_ids": ["73071c23-9d49-4657-aa4b-cd76dd341425"],
        "required_facts": ["五台山"],
    },
    {
        "case_id": "golden-v1-ret-008",
        "category": "检索",
        "question": "2025年4月16-18日大风沙尘霜冻过程影响了哪些地区",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-04-02"],
        "expected_chunk_ids": ["6fc76efa-bded-4716-9c29-bd4d8e04f2f8"],
        "required_facts": ["太原"],
    },
    {
        "case_id": "golden-v1-ret-009",
        "category": "检索",
        "question": "2025年4月20-21日降水大风过程哪里降水量最大",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-04-03"],
        "expected_chunk_ids": ["a2093593-73fa-447e-8d40-afae6db3c59e"],
        "required_facts": ["蒲县"],
    },
    {
        "case_id": "golden-v1-ret-010",
        "category": "检索",
        "question": "2025年5月2日雷暴大风过程的主要天气现象有哪些",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-05-01"],
        "expected_chunk_ids": ["e26784a9-ab67-403a-8782-8278e829bff6"],
        "required_facts": ["雷暴大风"],
    },
    {
        "case_id": "golden-v1-ret-011",
        "category": "检索",
        "question": "2025年5月21-22日暴雨过程有哪些强对流天气",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-05-05"],
        "expected_chunk_ids": ["1d3bfd3f-5fab-4f28-8404-9b933b4ad05e"],
        "required_facts": ["暴雨"],
    },
    {
        "case_id": "golden-v1-ret-012",
        "category": "检索",
        "question": "2025年7月12-18日持续性高温过程最高气温超过多少度",
        "expected_route": "hybrid",
        "expected_case_codes": ["2025-07-05"],
        "expected_chunk_ids": ["15ef3189-78c0-44da-87ca-49333ff6753a"],
        "required_facts": ["40"],
    },
    {
        "case_id": "golden-v1-stat-005",
        "category": "统计",
        "question": "2025年4月山西省发生了几次灾害过程",
        "expected_route": "structured_cases",
        "expected_case_codes": ["2025-04-01", "2025-04-02", "2025-04-03"],
        "required_facts": ["3"],
    },
    {
        "case_id": "golden-v1-stat-006",
        "category": "统计",
        "question": "2025年5月山西省发生了几次灾害过程",
        "expected_route": "structured_cases",
        "expected_case_codes": [
            "2025-05-01", "2025-05-02", "2025-05-03", "2025-05-04", "2025-05-05",
        ],
        "required_facts": ["5"],
    },
    {
        "case_id": "golden-v1-stat-007",
        "category": "统计",
        "question": "2025年7月山西有几次高温灾害过程",
        "expected_route": "structured_cases",
        "expected_case_codes": ["2025-07-05", "2025-07-06"],
        "required_facts": ["2"],
    },
    {
        "case_id": "golden-v1-stat-008",
        "category": "统计",
        "question": "2025年春季3月到5月山西省共发生多少次灾害过程",
        "expected_route": "agent_loop",
        "expected_case_codes": [
            "2025-03-01", "2025-03-02", "2025-03-03",
            "2025-04-01", "2025-04-02", "2025-04-03",
            "2025-05-01", "2025-05-02", "2025-05-03",
            "2025-05-04", "2025-05-05",
        ],
        "required_facts": ["11"],
    },
    {
        "case_id": "golden-v1-rag-007",
        "category": "RAG",
        "question": "2025年1月14-15日寒潮过程最低气温出现在哪里",
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-01-02"],
        "expected_chunk_ids": ["7bbd19a8-7d3d-4b2b-89ef-648244d176f7"],
        "required_facts": ["新荣"],
    },
    {
        "case_id": "golden-v1-rag-008",
        "category": "RAG",
        "question": "2025年3月1-3日雨雪过程伴随哪些天气",
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-03-01"],
        "expected_chunk_ids": ["c8a24cb7-ad27-4ab9-8400-4b61c587ebb5"],
        "required_facts": ["大风"],
    },
    {
        "case_id": "golden-v1-rag-009",
        "category": "RAG",
        "question": "2025年6月13-14日降水过程出现了多少站次短时强降水",
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-06-01"],
        "expected_chunk_ids": ["39e1d2ce-3083-432c-9fd7-b0a4c1c6941c"],
        "required_facts": ["66"],
    },
    {
        "case_id": "golden-v1-rag-010",
        "category": "RAG",
        "question": "2025年7月12-18日持续高温过程超过40℃的站点有多少",
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-07-05"],
        "expected_chunk_ids": ["4d4f333d-9061-4f89-99a3-5de6317b34d4"],
        "required_facts": ["100"],
    },
    {
        "case_id": "golden-v1-sim-005",
        "category": "相似",
        "question": "当前晋东南出现极端暴雨，帮我找相似历史过程并作出预警",
        "expected_route": "similar_cases",
    },
    {
        "case_id": "golden-v1-sim-006",
        "category": "相似",
        "question": "2025年6月27-28日强对流天气像历史上哪次过程",
        "expected_route": "similar_cases",
        "expected_case_codes": ["2025-06-02"],
    },
    {
        "case_id": "golden-v1-sim-007",
        "category": "相似",
        "question": "2025年4月11-13日极端大风过程有哪些相似个例",
        "expected_route": "similar_cases",
        "expected_case_codes": ["2025-04-01"],
    },
    {
        "case_id": "golden-v1-sim-008",
        "category": "相似",
        "question": "本次山西寒潮过程可以参考哪些历史个例",
        "expected_route": "similar_cases",
    },
    {
        "case_id": "golden-v1-mt-005",
        "category": "多轮",
        "question": "那次过程影响哪些地区",
        "conversation_setup": ["2025年7月23-26日北部暴雨最大降水量是多少"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-07-03"],
    },
    {
        "case_id": "golden-v1-mt-006",
        "category": "多轮",
        "question": "它的极大风速出现在哪里",
        "conversation_setup": ["帮我分析2025年7月28日强对流天气过程"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-07-04"],
    },
    {
        "case_id": "golden-v1-mt-007",
        "category": "多轮",
        "question": "最低气温是多少",
        "conversation_setup": ["帮我分析2025年2月5-8日寒潮大风过程"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-02-01"],
    },
    {
        "case_id": "golden-v1-mt-008",
        "category": "多轮",
        "question": "那次过程有哪些灾种",
        "conversation_setup": ["2025年5月8-9日强对流过程情况"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-05-02"],
    },
    {
        "case_id": "golden-v1-mt-009",
        "category": "多轮",
        "question": "具体降雪量是多少",
        "conversation_setup": ["2025年1月11日降雪天气过程"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-01-01"],
    },
    {
        "case_id": "golden-v1-mt-010",
        "category": "多轮",
        "question": "再描述一下7月最后两次高温",
        "conversation_setup": ["2025年7月山西发生了多少次灾害"],
        "expected_route": "agent_loop",
        "expected_case_codes": ["2025-07-05", "2025-07-06"],
    },
    {
        "case_id": "golden-v1-fault-003",
        "category": "故障",
        "question": "2024年7月山西省发生了哪些灾害过程",
        "expected_route": "agent_loop",
    },
    {
        "case_id": "golden-v1-fault-004",
        "category": "故障",
        "question": "2025年8月山西省有没有灾害记录",
        "expected_route": "agent_loop",
    },
    {
        "case_id": "golden-v1-fault-005",
        "category": "故障",
        "question": "2025年9月山西省暴雨过程有哪些",
        "expected_route": "agent_loop",
    },
    {
        "case_id": "golden-v1-fault-006",
        "category": "故障",
        "question": "火星今天的天气怎么样",
        "expected_route": "general_chat",
    },
]


def build_payload() -> dict:
    """幂等合并 canonical 样例、chunk 引用和新增样例。"""
    source = DATASET_OUTPUT if DATASET_OUTPUT.is_file() else SOURCE
    payload = json.loads(source.read_text(encoding="utf-8"))
    cases = deepcopy(payload["cases"])
    for case in cases:
        if case["case_id"] in CHUNK_BY_CASE_ID:
            case["expected_chunk_ids"] = CHUNK_BY_CASE_ID[case["case_id"]]
        if case["case_id"] in ROUTE_OVERRIDES:
            case["expected_route"] = ROUTE_OVERRIDES[case["case_id"]]
    existing_ids = {str(case.get("case_id") or "") for case in cases}
    cases.extend(
        deepcopy(case)
        for case in NEW_CASES
        if str(case.get("case_id") or "") not in existing_ids
    )
    payload["cases"] = cases
    payload["dataset_version"] = "golden-v1"
    payload["knowledge_version"] = "risk-rebuild-20261111"
    return payload


def main() -> int:
    """生成数据集和哈希一致的 manifest。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    DATASET_OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    dataset = GoldenDataset.model_validate(payload)
    categories: dict[str, int] = {}
    for case in dataset.cases:
        categories[case.category] = categories.get(case.category, 0) + 1
    manifest = {
        "dataset_version": dataset.dataset_version,
        "created_at": "2026-11-16",
        "category_distribution": categories,
        "knowledge_version": dataset.knowledge_version,
        "prompt_version": "rebuild-v1",
        "model_config": {
            "provider": "dashscope",
            "chat_model": "qwen3.7-flash",
            "supervisor_model": "qwen3.8-flash",
            "temperature": 0.1,
        },
        "dataset_sha256": dataset.dataset_sha256(),
    }
    MANIFEST_OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"dataset={DATASET_OUTPUT}")
    print(f"manifest={MANIFEST_OUTPUT}")
    print(f"cases={len(dataset.cases)}")
    print(f"categories={categories}")
    print(f"sha256={manifest['dataset_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
