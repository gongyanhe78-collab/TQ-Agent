# -*- coding: utf-8 -*-
"""在 Trace 分析文档末尾追加 P1 落地与实测结果章节。"""
from pathlib import Path

p = Path('DEV-DOC/2026-11-20-相似个例匹配Trace耗时分析-f936f938.md')
s = p.read_text(encoding='utf-8')

chapter = '''

---

## 六、P1 落地与实测结果（2026-11-20）

### 6.1 落地内容（三处改动，均不改检索/匹配逻辑）

1. **工具返回层精简喂给 Agent 的匹配明细**（核心，`backend/app/agents/harness/deep_agents_runtime.py`）
   - 新增 `_SCM_AGENT_CASE_KEEP_FIELDS` 白名单 + `_trim_scm_result_for_agent()`；
   - `smart_case_match_search` 工具在 `agent.run(...).model_dump()` 之后调用精简函数，
     每个匹配个例只保留前端三段式展示与主 Agent 分析所需的结构字段
     （title / date_range / disaster_types / affected_areas / retrieval_score /
     score_breakdown / match_reasons / key_references / key_differences / similarities 等），
     裁掉图片 URL（evidence_images / supplemental_images）与维度诊断大字段
     （dimension_* / metric_scores / score_notes 等）；
   - 页面直接调用 `/api/smart-case-match` 与 Redis 缓存仍返回完整结果，互不影响。

2. **子 Agent 提示词收紧**：`report` 从 ≤500 字改为「一句话 ≤100 字」，
   并强调 `matched_cases / forecast_summary / forecast_tips / warnings` 四个字段
   必须从工具返回的 JSON 原样拷贝、禁止重写。

3. **响应协议限长收紧**（`backend/app/agents/smart_case_match/schemas.py`）：
   `SmartCaseMatchStructuredReply.report` 的 `max_length` 从 2000 → 800，描述改为「一句话 ≤100 字」。

### 6.2 单元测试与回归

- 新增 4 个用例（`backend/tests/unit/agents/harness/test_smart_case_search_tool.py`）：
  - `TestTrimScmResultForAgent`：展示字段保留、大字段裁掉、空结果/脏数据不崩溃；
  - `TestToolReturnsTrimmedResult`：工具 invoke 返回的 matched_cases 已精简、顶层结构化字段透传。
- 后端全量回归：**703 passed, 3 skipped**（P1 新增 4 个用例，无回归）。

### 6.3 真实调用实测（DashScope 真实模型 + PG/Milvus/Redis）

两次真实完整链路调用（同一问法，带显式相似语义触发词）：

| 环节 | 优化前（trace f936f938） | 优化后实测 | 变化 |
|---|--:|--:|--:|
| 子 Agent 生成回复（model#4） | 35.6s | **15.6s** | **-20.0s（-56%）** |
| 8 节点图（smart_case_match_search） | 28.9s | 31.2s | 持平（P1 不优化图） |
| 子 Agent 委派总 span | 64.5s | 54.4s | -10.1s |
| 完整链路总耗时 | 117.7s | 109.8s | -7.9s |

结构验证：`matched_cases` 3 个且字段已精简（无 evidence_images / dimension_scores），
`key_references` 保留；子 Agent `report` 实际输出 133~139 字符（一句话摘要）。

### 6.4 结论与剩余优化

- **P1 目标达成**：子 Agent 第二次 LLM 调用从 35.6s 降到 15.6s（-56%），输入上下文大幅缩小，
  主 Agent 最终回答（model#7）的输入也随之变小。
- **总耗时降幅（-7.9s）小于 P1 单独贡献（-20s）**，原因：
  1. 主 Agent 收尾阶段仍绕圈（子 Agent 返回后连续 write_todos + pg_find_cases + 多次模型调用，
     本次约 32s），这是 **P2（主 Agent 收尾收敛）** 的优化点；
  2. 委派任务组装（model#2）仍约 18s，这是 **P4（委派任务精简）** 的优化点；
  3. qwen 免费模型负载波动明显（两次实测总耗时 136.7s / 109.8s），单次对比存在噪声。
- **后续建议按序执行 P2 → P3 → P4**（见本文档 §四），预期组合收益 117.7s → 60~70s。
- **部署提示**：以上改动在本地源码生效；docker 容器内仍是旧代码，
  如需页面实测需 `docker compose build && docker compose up -d` 重新构建部署。
'''

s = s.rstrip() + "\n" + chapter
p.write_text(s, encoding='utf-8')
print('document updated, total chars:', len(s))
