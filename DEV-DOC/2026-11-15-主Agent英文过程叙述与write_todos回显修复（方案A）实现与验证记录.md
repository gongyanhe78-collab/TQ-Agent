# 主 Agent 英文过程叙述与 write_todos 回显修复（方案 A）实现与验证记录

- 日期：2026-11-15
- 分支：codex/rebuild
- 状态：已实现并验证

## 一、问题现象

用户截图显示：回答开头出现一段**英文过程叙述**（例如 "I'll break this down into steps…"）、**write_todos 计划 JSON 回显**、以及 "Now let me compile…" 之类的收尾确认语，之后才是中文正文。这类过程性文字混入最终回答，影响可读性与交付质量。

## 二、根因分析

1. **最终答案取的是主 Agent 最后一条 AIMessage 原文**：`_extract_final_answer()` 直接把 Deep Agent 主 Agent（qwen3.8-flash）最后一条消息的 content 原样当作最终答案，中间过程叙述没有被过滤/剥离。
2. **langchain 默认 TodoListMiddleware 是全英文**：它注入的 system_prompt 与工具描述都是英文，模型在"规划语境"下倾向用英文表达思考过程，这些内容容易漏到最终消息里。
3. **系统提示缺少"输出格式"硬约束**：`_PRODUCTION_SYSTEM_PROMPT` 第 6 条只写了"不要只输出已完成、不要在最后一条消息前结束"，没有明确"最终回答必须用中文、禁止过程叙述与计划回显"，模型缺少强约束。

## 三、方案 A（提示词约束，治本）

不改抽取逻辑、不动前端，直接从提示词层面把"中文结论输出"固化成硬约束：

- 把 langchain 默认英文 `TodoListMiddleware` 提示替换为**中文版 write_todos 规划提示**（系统提示 + 工具描述），并在收尾要求中明确：最终答案必须用中文直接给结论正文，禁止思考过程、英文叙述或待办清单 JSON 回显。
- 强化 `_PRODUCTION_SYSTEM_PROMPT` 第 6 条：最终回答必须用中文直接给出用户要的结论；禁止思考过程、英文叙述、write_todos 计划 JSON 回显或"已完成"确认语；最终消息只包含结论正文，并在最后一条消息给出。

## 四、改动清单

### 4.1 backend/app/agents/harness/deep_agents_runtime.py

- 新增 `_WRITE_TODOS_SYSTEM_PROMPT`（中文版 write_todos 系统提示）与 `_WRITE_TODOS_TOOL_DESCRIPTION`（中文版工具描述），两者末尾都带"收尾要求"：最终答案必须用中文直接给结论正文，禁止输出思考过程、英文叙述或待办清单 JSON 回显。
- `build_production_agent()` 中将 `TodoListMiddleware()` 改为：
  `TodoListMiddleware(system_prompt=_WRITE_TODOS_SYSTEM_PROMPT, tool_description=_WRITE_TODOS_TOOL_DESCRIPTION)`。
- `_PRODUCTION_SYSTEM_PROMPT` 第 6 条改写为强约束（见第三节）。

### 4.2 backend/tests/unit/agents/harness/test_production_agent.py

- 新增 `TestChineseTodoPrompt` 三个用例：
  1. `test_production_prompt_forbids_process_narration`：断言第 6 条强制中文结论、禁止英文叙述与 JSON 回显；
  2. `test_custom_todo_prompt_is_chinese`：断言自定义 write_todos 提示为中文且含收尾要求；
  3. `test_build_production_agent_uses_custom_todo_middleware`：patch `deepagents.create_deep_agent`，断言 middleware 传入了自定义提示。
- 修复两个**预存测试缺陷**（与方案 A 无关，但阻塞测试文件全绿）：
  1. `_fake_tools()` 补充 `smart_case_match_search` 假工具（`build_subagent_specs` 已注册 4 个子 Agent，缺该工具会 `KeyError: 'smart_case_match_search'`），并把 `test_three_isolated_subagents_with_tool_whitelist` 断言从 3 个子 Agent 更新为 4 个；
  2. `_FakeClient.chat()` 增加 `model`/`**kwargs` 参数（`DashScopeChatModel._generate` 固定传 `model=...`，导致 S6 委派单测 TypeError）。

## 五、验证记录

### 5.1 单元测试

- `python -m unittest tests.unit.agents.harness.test_production_agent -v`：7 个用例全部通过。
- 全量 `python -m unittest discover -s tests/unit -t . -p "test_*.py"`：349 个用例全部通过，0 失败。

### 5.2 真实调用（后端 127.0.0.1:8001，提权访问 LLM）

**问题 1（截图同款）："2025年1-5月山西大风灾害统计"（跑 2 次）**

- 两次回答均以 `## 2025年1—5月山西省大风灾害统计` 中文标题直接开头；
- 开头 200 字符无英文、无 write_todos JSON 回显；
- `route=agent_loop`、`llm_status=ok`、`termination=completed`。

**问题 2（回归，M1 用例）：晋东南极端暖区暴雨分析预警**

- 相似个例匹配子 Agent 正常执行，`matched_cases` 返回 Top3（含分数拆解、参考依据、差异、图件 URL）；
- 最终回答为纯中文 Markdown 研判报告（过程定性 → Top3 表格 → 预警建议 → 服务周期建议）；
- 无英文开头、无 todos 回显；`route=agent_loop`、`llm_status=ok`、无 warning。

说明：模型行为存在方差，结论基于 2 次同类问题 + 1 次回归验证。

## 六、结论与后续

- 方案 A 生效：主 Agent 最终回答不再混入英文过程叙述与 write_todos 计划回显，且不影响相似个例委派链路。
- 若个别场景仍偶发英文开头（模型方差），可考虑在 `_extract_final_answer()` 侧增加兜底过滤（剥离开头英文叙述/JSON 块），作为后续增强，不属于本次改动范围。
