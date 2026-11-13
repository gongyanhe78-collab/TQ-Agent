"""回答层评测 judge 调用层：claim 拆解、引用支撑、正确性判定与证据格式化。

独立于运行期代码，只依赖 app.services.model_client.chat 的 DashScopeChatClient.chat()。
judge 模型默认 qwen3.7-flash（temperature=0），所有判定只输出严格 JSON。
"""

from __future__ import annotations

import json
import re
from typing import Any

# 回答中引用编号格式：[C1] [P2] [R1] [I3]，支持中英文括号。
_CITATION_PATTERN = re.compile(r"[\[【]([RPIC]\d+)[\]】]")

# ---- judge prompt（中文） ----
CLAIM_SYSTEM = """你是气象灾害问答评测助手。任务：把模型回答拆成最小可验证断言（claim），并标注每个 claim 引用的证据编号。

规则：
1. 按语义切分：一个句子可拆成多个独立断言（例："最高气温46.8℃出现在介休樊王"拆成"最高气温为46.8℃"与"出现地点为介休樊王"）。
2. 排除与事实无关的元话与评论句："根据资料分析""综上所述"，以及"证据未提供XX""P1 中只有指标"这类对证据的评论（不是可验证的事实断言）；但保留结论性句子。
3. 每个 claim 必须标注它引用的证据编号（形如 [C1] [P2] [R1] [I3]）；回答里没有引用编号的标注空数组 []。
4. 只输出 JSON，不要输出其他文字：
{"claims":[{"id":1,"text":"最高气温为46.8℃","cited_ids":["C1"]}]}"""

SUPPORT_SYSTEM = """你是气象灾害问答评测助手。任务：判断每个 claim 是否被它引用的证据文本支撑。

规则：
1. 支撑：证据文本明确包含该 claim 的事实（数值/地点/结论）。允许等价表述（"46.8℃" vs "46.8摄氏度"、"毫米" vs "mm"）。
2. 数值：完全一致，或可由证据推导（区间 35-46.8 包含 46.8 视为支撑；"8-10级"推导"9级"视为支撑）；单位不同但数值与量纲一致视为等价。
3. 地点：必须一致，或可推导归属（证据"介休樊王"支撑 claim"晋中市"）。
4. 不支持：证据中无此事实，或与证据冲突（编造数值/地点/结论）。
5. 证据为空时：supported 一律 false，reason 写"无引用证据"。
6. 只输出 JSON，不要输出其他文字：
{"verdicts":[{"id":1,"supported":true,"reason":"证据包含最高气温46.8℃"}]}"""

CORRECT_SYSTEM = """你是气象灾害问答评测助手。任务：判断模型回答是否回答了问题且答案正确。

规则（宽松模式）：
1. 回答包含黄金答案的关键数字/地名/结论即算正确；措辞不同、格式不同、补充解释不扣分（如"46.8℃"与"46.8 摄氏度"等价）。
2. 数值区间包含视为正确：黄金答案 40℃，回答"37~40℃"或"最高 40℃"均判正确；单位不同但量纲一致（毫米 vs mm）也判正确。
3. 回答拒答（"无法回答/未提供/没有检索到证据"）而黄金答案存在 → 不正确。
4. 回答与黄金答案数值/地点冲突（无法通过区间包含或等价表述消解）→ 不正确。
5. 只输出 JSON，不要输出其他文字：
{"correct":true,"reason":"回答包含46.8℃与介休樊王"}"""


def _parse_json(text: str) -> dict[str, Any] | None:
    """从模型输出提取 JSON 对象：去掉 markdown 代码块围栏后解析。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        return None


def _ask_json(chat: Any, system: str, user: str, retries: int = 2) -> dict[str, Any]:
    """调用 judge 模型并解析 JSON；解析失败时重试一次追加修正指令。"""
    for attempt in range(retries + 1):
        reply = chat.chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,
        )
        text = str(reply.get("content") or "").strip()
        payload = _parse_json(text)
        if payload is not None:
            return payload
        user = "上次输出不是合法 JSON，请只输出合法 JSON：" + text
    return {}


def split_claims(chat: Any, answer: str) -> list[dict[str, Any]]:
    """judge 把回答拆成 claim 列表（含 cited_ids）。"""
    payload = _ask_json(chat, CLAIM_SYSTEM, f"模型回答：\n{answer}")
    claims = payload.get("claims") or []
    return [
        {
            "id": int(item.get("id", index + 1)),
            "text": str(item.get("text", "")).strip(),
            "cited_ids": [str(c) for c in item.get("cited_ids") or []],
        }
        for index, item in enumerate(claims)
        if str(item.get("text", "")).strip()
    ]


def judge_support(
    chat: Any,
    claims: list[dict[str, Any]],
    evidence_map: dict[str, str],
) -> list[dict[str, Any]]:
    """逐批判断每个 claim 是否被其引用证据支撑（批大小 8 控制上下文长度）。"""
    verdicts: list[dict[str, Any]] = []
    for start in range(0, len(claims), 8):
        batch = claims[start : start + 8]
        lines = []
        for claim in batch:
            cited = claim["cited_ids"]
            evidence = "；".join(evidence_map.get(cid, "") for cid in cited) or "（无引用证据）"
            lines.append(f"Claim {claim['id']}: {claim['text']}\n引用证据: {evidence}")
        payload = _ask_json(chat, SUPPORT_SYSTEM, "\n\n".join(lines))
        by_id = {int(v.get("id")): v for v in (payload.get("verdicts") or [])}
        for claim in batch:
            verdict = by_id.get(claim["id"], {})
            verdicts.append({
                "id": claim["id"],
                "text": claim["text"],
                "cited_ids": claim["cited_ids"],
                "supported": bool(verdict.get("supported")),
                "reason": str(verdict.get("reason", "")),
            })
    return verdicts


def judge_correctness(chat: Any, question: str, answer: str, ground_truth: str) -> dict[str, Any]:
    """宽松 judge：回答是否包含黄金答案关键信息。"""
    user = f"问题：{question}\n模型回答：{answer}\n\n黄金答案：{ground_truth}"
    payload = _ask_json(chat, CORRECT_SYSTEM, user)
    return {
        "correct": bool(payload.get("correct")),
        "reason": str(payload.get("reason", "")),
    }


def _format_metric(metric: dict[str, Any]) -> str:
    """把单条指标字典压缩成一行文本（保留地点/日期/站数等关键字段）。"""
    value = f"{metric.get('value')}{metric.get('unit') or ''}"
    parts = [f"{metric.get('name') or metric.get('code')}={value}"]
    if metric.get("scale"):
        parts.append(metric["scale"])
    if metric.get("location"):
        parts.append(metric["location"])
    if metric.get("occurred_on"):
        parts.append(metric["occurred_on"])
    if metric.get("stat_count") is not None:
        parts.append(f"{metric['stat_count']}站")
    if metric.get("source_text"):
        parts.append(f"原文：{metric['source_text']}")
    return "（".join([parts[0], "，".join(parts[1:]) + "）"] if len(parts) > 1 else parts[0])


def _format_case(case: dict[str, Any]) -> str:
    """把个例字典压缩成 judge 可读文本（灾种/区域/指标）。"""
    blocks = [f"{case.get('case_code')}｜{case.get('title')}"]
    if case.get("disasters"):
        blocks.append("灾种：" + "、".join(case["disasters"]))
    if case.get("regions"):
        blocks.append("区域：" + "、".join(case["regions"]))
    metrics = [_format_metric(m) for m in (case.get("metrics") or [])]
    if metrics:
        blocks.append("指标：" + "；".join(metrics[:12]))
    return "\n".join(blocks)


def build_evidence_map(response: dict[str, Any]) -> dict[str, str]:
    """把 response 的 citations 映射为 {citation_id: 证据全文}，供 claim 支撑判断使用。"""
    chunks_by_id = {c["chunk_id"]: c for c in response.get("chunks") or []}
    cases_by_id = {c["case_id"]: c for c in response.get("cases") or []}
    refs_by_id = {c["case_id"]: c for c in response.get("reference_cases") or []}
    images_by_id = {i["image_id"]: i for i in response.get("images") or []}
    evidence_map: dict[str, str] = {}
    for citation in response.get("citations") or []:
        cid = str(citation.get("citation_id"))
        kind = citation.get("evidence_type")
        if kind == "text_chunk" and citation.get("chunk_id") in chunks_by_id:
            chunk = chunks_by_id[citation["chunk_id"]]
            evidence_map[cid] = f"{chunk.get('title')}\n{chunk.get('text')}"
        elif kind in ("structured_case", "reference_case") and citation.get("case_id") in cases_by_id:
            evidence_map[cid] = _format_case(cases_by_id[citation["case_id"]])
        elif kind == "reference_case" and citation.get("case_id") in refs_by_id:
            evidence_map[cid] = _format_case(refs_by_id[citation["case_id"]])
        elif kind == "image" and citation.get("image_id") in images_by_id:
            evidence_map[cid] = "图注：" + str(images_by_id[citation["image_id"]].get("caption", ""))
        else:
            evidence_map[cid] = "（无证据文本）"
    return evidence_map


def available_citation_ids(response: dict[str, Any]) -> set[str]:
    """返回本次回答可用的全部引用编号。"""
    return {str(c.get("citation_id")) for c in response.get("citations") or [] if c.get("citation_id")}


def evidence_texts(response: dict[str, Any]) -> list[str]:
    """提取本次回答的证据块全文（供 RAGAS faithfulness 使用）。"""
    texts: list[str] = []
    for chunk in response.get("chunks") or []:
        texts.append(f"{chunk.get('title')}\n{chunk.get('text')}")
    for case in response.get("cases") or []:
        texts.append(_format_case(case))
    return texts or ["无证据"]
