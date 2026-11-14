# 2026-11-14 dispatch_pg 过滤器类型缺陷修复与类似问题排查方案

> 状态：待实施（本次仅分析与方案，不改代码）
> 关联分支：codex/rebuild
> 关联 trace：34e68e6befc0c01662e02954f472723d（2026-11-14 03:20:13 UTC）

---

## 一、问题现象

- 用户提问"这次晋南暴雨有没有类似的历史过程可以参考？"，意图识别正确（route=similar_cases），但 **Deep 图从未执行、smart_case_match_agent 从未被委派**。
- 响应 `termination_reason=internal_error`，`warnings` 里出现：
  - `Agent 循环终止：internal_error`
  - `'dict' object has no attribute 'to_dict'`
- Langfuse trace 形态：`supervisor_query → deep_prepass.step_1(0s) → pg_agent.step_2(0s) → degraded`，两个预检 span 都是 0 秒（即瞬间抛异常，子 Agent 未真正跑起来）。

## 二、根因分析

### 2.1 直接根因：dispatch.py 第 43 行对 dict 调用 `.to_dict()`

`backend/app/agents/supervisor/dispatch.py` 的 `dispatch_pg()`：

```python
count_mode = bool(slots.get("count_question"))
filters = _count_filters(slots) if count_mode else (
    fast.filters if fast is not None else None        # ← 非计数模式：filters 是 dict
)
...
"filters": filters.to_dict() if filters else None,   # ← dict 无 to_dict() → AttributeError
```

类型事实（已逐处核对源码）：

| 变量 | 实际类型 | 来源 |
| --- | --- | --- |
| `_count_filters(slots)` | `QueryFilters`（有 `.to_dict()`） | dispatch.py:129，由槽位重建 |
| `fast.filters` | `dict[str, Any]`（**无 `.to_dict()`**） | `RetrievalResult.filters` 声明即 dict；`retrieval.py:125/249/287/344` 全部用 `filters=filters.to_dict()` 写入 |

因此：
- **计数模式**（count_question=True）：`filters` 是 QueryFilters → `.to_dict()` 合法 → 正常。
- **非计数 + 预检命中**（如相似个例）：`filters` 是 dict → `.to_dict()` 抛 `AttributeError`。

### 2.2 为什么之前没暴露，C1 之后才炸

- C1 修改前：相似个例类问题在 `_answer_impl` 中"预检证据充分即短路"（fast_path），**根本不走 dispatch_pg**，这个潜伏 bug 一直没机会触发。
- C1 修改后：`_needs_deep_agent()` 对 `route=similar_cases` 强制返回 True，预检命中也不短路 → 首次进入 `_run_deep_agent` → `dispatch_pg` → 暴露 bug。

### 2.3 为什么单元测试全绿（测试夹具的 falsy 陷阱）

现有测试夹具 `_fake_result()` 里 `filters={}`（**空 dict，falsy**）：

```python
"filters": filters.to_dict() if filters else None,   # 空 dict → else 分支 → 不调用 to_dict()
```

而**真实环境** `RetrievalResult.filters` 是 `QueryFilters().to_dict()` 的产物，恒为 9 键的非空 dict（已用脚本验证 `bool(...)=True`）：

```python
{"disasters": [], "regions": [], "year": None, "start_date": None, "end_date": None,
 "start_month_day": None, "end_month_day": None, "primary_disaster_only": False, "metrics": []}
```

非空 dict 走 `if filters` 分支 → 必然调用 `.to_dict()` → 必然崩溃。
**这是测试没发现、真实一调就崩的根本原因**（最小复现已本地验证）：

```
REPRODUCED: AttributeError: 'dict' object has no attribute 'to_dict'
```

### 2.4 异常被"吞掉"的路径（可观测性缺口）

`backend/app/agents/supervisor/agent.py` 的 `_run_deep_agent()`：

```python
except Exception as exc:
    # 静默回退确定性 Agent 循环，不记录任何 warning / observation
    return self._run_agent_loop(question, filters, top_k, slots, fast, tracker)
```

- `_run_deep_agent` 的预检 `dispatch_pg` 抛 AttributeError → 被这里**静默捕获**，原因不落 trace、不进 warnings；
- 降级后的 `_run_agent_loop` **再次调用 `dispatch_pg`** → 再次抛同样的异常 → 才被 `_run_agent_loop` 的 `except Exception` 捕获并 `_degrade(..., "internal_error", extra_warning=str(exc))`；
- 最终用户只看到 `internal_error` 和一句 `'dict' object has no attribute 'to_dict'`，且整整跑了两遍失败的预检（trace 里的 step_1/step_2 即两次失败）。

## 三、修复方案（最小改动，不重构）

### 3.1 主修：dispatch_pg 统一 filters 为 dict（推荐）

`pg_agent.run()` 的入口 `filters_from_dict(task.context.get("filters"))` **本来就只接受 dict**（`pg_agent/agent.py:15-42`），所以正确方向是让 `dispatch_pg` 统一产出 dict，而不是把 dict 还原成 QueryFilters 再转一遍。

**方案 A（推荐）**：在 dispatch_pg 内部分支时就统一类型：

```python
def dispatch_pg(question, slots, fast, tracker, pg_agent):
    count_mode = bool(slots.get("count_question"))
    if count_mode:
        filters_dict = _count_filters(slots).to_dict()
    else:
        filters_dict = dict(fast.filters) if fast is not None else None
    task = TaskMessage(
        ...
        context={
            "question": question,
            "filters": filters_dict,      # 恒为 dict | None，与 pg_agent 契约一致
            ...
        },
    )
```

要点：
- `_count_filters(slots).to_dict()` 与 `fast.filters` 的字段格式**完全一致**（都是 `QueryFilters.to_dict()` 的 9 键格式，已核对 retrieval.py 与 dispatch.py），下游 `filters_from_dict` 无感知。
- 消灭"同一变量两种类型"（QueryFilters ↔ dict）的根隐患。
- `dict(fast.filters)` 做浅拷贝，避免把检索结果对象直接塞进任务上下文。

**方案 B（最小 diff）**：仅改第 43 行，兼容两种形态：

```python
"filters": (
    filters.to_dict() if isinstance(filters, QueryFilters)
    else (dict(filters) if filters else None)
),
```

不推荐 B 作为最终形态：虽然能修，但保留"同一变量两种类型"的隐患，后续再有人改动仍可能踩坑。**建议按 A 实施**（A 的 diff 同样很小）。

### 3.2 防御 1：`_run_deep_agent` 异常不再静默

给 `_run_agent_loop` 增加可选参数 `extra_warning: str = ""`，并在构造 `AgentState` 时并入 `warnings`；`_run_deep_agent` 的 except 分支改为：

```python
except Exception as exc:
    return self._run_agent_loop(
        question, filters, top_k, slots, fast, tracker,
        extra_warning=f"Deep 预检/图调用异常：{type(exc).__name__}: {exc}",
    )
```

收益：
- 预检失败原因直接出现在最终响应 `warnings` 与 Langfuse observation 中，用户/排查者一眼可见；
- 即使 `_run_agent_loop` 内再次失败，`_degrade` 的 `extra_warning` 也能带出完整原因，不再只显示 `internal_error`。

### 3.3 防御 2：类型归一化与注解（防"同名类型漂移"复发）

- 在 dispatch.py 增加一个私有归一化函数并复用：

```python
def _filters_to_payload(filters: QueryFilters | dict[str, Any] | None) -> dict[str, Any] | None:
    """把 QueryFilters 或 dict 统一转为 pg_agent 期望的 dict 载荷。"""
    if filters is None:
        return None
    if isinstance(filters, QueryFilters):
        return filters.to_dict()
    return dict(filters)
```

- 排查发现的"同名类型漂移"隐患（本次未触发，建议注解约束）：
  - `AgentState.filters` 是 `QueryFilters | None`（`state.py:14`），而 `RetrievalResult.filters` 是 `dict[str, Any]`（`models.py`）。两者同名不同义，若有人把 `RetrievalResult.filters` 误塞进 `AgentState.filters`，`_build_result` 里 `state.filters.to_dict()`（agent.py:468）会同样崩溃。建议保留类型注解并在构造 AgentState 处加断言/注释，不新增运行时校验。

### 3.4 测试补齐（关键）

1. **修正既有夹具的 falsy 陷阱**：`test_supervisor.py` / `test_deep_path.py` 的 `_fake_result()` 中 `filters={}` 改为 `QueryFilters().to_dict()`（真实形态），让所有走 dispatch_pg 的既有用例在真实数据形态下通过。
2. **dispatch_pg 直接单测**（新增 `test_dispatch.py`）：
   - 非计数 + `fast.filters` 为真实 to_dict 产物 → 不抛异常，且 `pg_agent.run` 收到的 `context["filters"]` 是 dict；
   - 计数模式 → `context["filters"]` 为完整 9 键 dict；
   - `fast=None` 非计数 → `context["filters"]` 为 None。
3. **集成用例**（test_supervisor.py 新增）：非计数 + fast 有值（非空 dict filters）+ deep_agent 配置 → 断言 `termination_reason != "internal_error"`，且 `pg_agent.run` 收到 dict 形态 filters、Deep 图正常委派。

## 四、类似问题排查结论（全量核对）

### 4.1 `.to_dict()` 调用点（全仓库，约 40 处）

按输入类型逐一核对，**仅 dispatch.py:43 一处把 dict 当模型对象用**，其余全部安全：

| 位置 | 输入类型 | 结论 |
| --- | --- | --- |
| `supervisor/agent.py:99` | QueryFilters（API `QueryFiltersRequest.to_domain()` 产物） | 安全 |
| `supervisor/agent.py:468` | QueryFilters（`AgentState.filters`） | 安全 |
| `supervisor/state.py:53-56` | CaseEvidence/ChunkEvidence/CountEvidence 模型对象 | 安全 |
| `services/query/retrieval.py:125/249/287/344` | QueryFilters | 安全（产出 dict 写入 RetrievalResult.filters，属正常契约） |
| `services/query/qa.py`、`models.py` 各 to_dict | 模型对象 | 安全 |
| **`supervisor/dispatch.py:43`** | **fast.filters（dict）** | **✗ 缺陷** |

### 4.2 `filters.*` 属性访问点（全仓库）

| 位置 | 变量类型 | 结论 |
| --- | --- | --- |
| `dispatch.py:109-113`（slots_from_intent） | QueryFilters（intent.filters） | 安全 |
| `retrieval.py:361/372-378` | QueryFilters 参数 | 安全 |
| `intent.py` 内部 | QueryFilters | 安全 |
| `query_repository.py:86-137/302-335` | QueryFilters（由 pg_tools/pg_agent 传入） | 安全 |
| `pg_agent/strategies.py:33-153` | QueryFilters（pg_agent 内 `filters_from_dict` 还原） | 安全 |
| `pg_agent/agent.py:121-126/190-195` | QueryFilters（`filters_from_dict` 还原） | 安全 |
| **`dispatch.py:35`** | **fast.filters（dict）** | **✗ 缺陷（喂给 4.1 的 to_dict）** |

### 4.3 其他同类风险排查

- `dispatch_milvus` / `dispatch_object`：不处理 filters，无同类问题。
- `deep_agents_runtime` / `harness` / `protocol` / `evidence` / `registry`：全仓库搜索无 filters 处理，无问题。
- `slots_from_intent` → `_count_filters` 的往返一致性（isoformat 日期 ↔ `_parse_iso` 还原、comparison_* 槽位）已核对一致，无问题。
- `_degrade` 里 `self.qa.answer(filters=filters)` 透传的是 QueryFilters，`qa.answer` 再传给 `retrieval.retrieve(filters=QueryFilters)`，类型一致，安全。
- **结论：同类"把 dict 当模型对象用"的缺陷当前只有 dispatch.py:43 一处；另有 `_run_deep_agent` 静默降级（可观测性缺口）和 `AgentState.filters`/`RetrievalResult.filters` 同名不同类型（漂移隐患，未触发）两处需要一并加固。**

### 4.4 环境因素（影响真实验证）

- 本地 PG 5432 未监听（连接被拒）：即使修复 dispatch_pg，PG Agent 仍会因数据库不可用失败（`pg_agent.run` 内部 `_search` 抛错 → FAILED），Deep 图可能拿不到预检证据。
- Milvus 19530 端口在跑但根路径 404。
- 因此修复后的**真实验证需要先启动 PG**；在 PG 不可用期间可用 mock 单测验证 dispatch_pg 不再抛异常、契约正确。

## 五、修复后验证步骤

1. 单元测试：`cd backend; python -m unittest discover -s tests/unit/agents/supervisor -t . -p "test_*.py"`（现有 43 个 + 新增用例全绿）。
2. 启动 PG 后真实调用：`POST /api/query`，body `{"question":"这次晋南暴雨有没有类似的历史过程可以参考？","top_k":10}`，确认：
   - 响应 `termination_reason=completed`，warnings 不再含 `'dict' object has no attribute 'to_dict'`；
   - Langfuse trace 出现 `smart_case_match_agent` 委派 span 与子 Agent 回复（agent_runs 里 type=delegate 记录）。
3. 回归：计数类（1月 vs 7月对比）、普通检索问答各跑一条，确认无 internal_error。


---

## 六、实施与验证记录（2026-11-14 已完成）

### 6.1 实际改动

| 文件 | 改动 |
| --- | --- |
| `backend/app/agents/supervisor/dispatch.py` | `context["filters"]` 由 `filters.to_dict() if filters else None` 改为 `_filters_to_payload(filters)`；新增 `_filters_to_payload()`（QueryFilters→to_dict、dict→浅拷贝、None→None） |
| `backend/app/agents/supervisor/agent.py` | `_run_agent_loop` 新增 `extra_warning=""` 参数并并入 AgentState.warnings；`_run_deep_agent` 的 except 分支把 `Deep 预检/图调用异常：<异常>` 透传为 warning |
| `backend/tests/unit/agents/supervisor/test_dispatch.py` | 新增：dispatch_pg filters 契约单测（dict 透传 / 计数 to_dict / None / 归一化函数） |
| `backend/tests/unit/agents/supervisor/test_supervisor.py` | `_fake_result` 的 `filters={}` 改为 `QueryFilters().to_dict()`（真实形态，杜绝 falsy 陷阱）；新增 `test_similar_cases_fast_hits_not_internal_error` 集成回归用例 |
| `backend/tests/unit/agents/supervisor/test_deep_path.py` | `_build_supervisor` 的 `filters={}` 改为 `QueryFilters().to_dict()`（真实形态） |

### 6.2 单元测试

- `python -m unittest discover -s tests/unit/agents/supervisor -t . -p "test_*.py"` → **48 个全部通过**（含新增 5 个 dispatch 用例 + 1 个集成回归用例）。
- 后端全量 `python -m unittest discover -s tests/unit -t . -p "test_*.py"` → **305 个全部通过**，无回归。

### 6.3 最小复现（修复前 → 修复后）

```
# 修复前：dispatch_pg 传真实 fast.filters（QueryFilters().to_dict() 产物）
REPRODUCED: AttributeError: 'dict' object has no attribute 'to_dict'

# 修复后：不再抛异常，pg_agent 收到 dict 形态 filters
NO ERROR (fixed)
filters 类型: dict
```

### 6.4 真实调用验证（POST /api/query，问题=晋南暴雨相似个例）

- `termination_reason=completed`（修复前为 `internal_error`），warnings 不再含 `'dict' object has no attribute 'to_dict'`。
- PG 预检真实执行：`pg_agent` completed（234ms，命中 5 个结构化个例）+ `object_agent` completed（8 张图件）。
- Langfuse trace `cb1a12d2c149aa708d0a1d37a9504d2a` span 树：

```
supervisor_query (1.52s)
├── deep_prepass.step_1 (0.22s) ─ pg_find_cases (0.21s)     ← 预检真实查库，不再 0s 崩溃
├── risk_supervisor_deep_agent (0.17s, ERROR)               ← Deep 图：LLM 端点连接失败
│   └── model → DashScopeChatModel (ERROR)                  ← 外部网络问题，非代码问题
├── pg_agent.step_2 (0.23s) ─ pg_find_cases (0.23s)         ← 降级后 PG 再次成功
├── object_agent.step_3 (0.14s) ─ object_lookup_images
└── synthesize ─ chat.answer
```

### 6.5 遗留环境问题（需用户侧确认，非本次代码范围）

- 外部 LLM 端点 `llm-7p3f7tdus2jpanrt.cn-beijing.maas.aliyuncs.com`（阿里云 MaaS）HTTPS 连接失败：
  `ConnectionError ... [WinError 10013] 以一种访问权限不允许的方式做了一个访问套接字的尝试`。
- 后果：Deep 图（`risk_supervisor_deep_agent`）未能完成 LLM 规划与 `smart_case_match_agent` 委派，自动降级到确定性 Agent 循环（服务不挂，PG 预检与图件正常）。
- 建议排查：Windows 防火墙对 `python.exe` 的出站规则、系统代理/网络环境（是否需 VPN/内网）、该域名当前是否可达（浏览器直接访问测通）。
- 网络恢复后重测该问题，确认 trace 出现 `smart_case_match_agent` 委派 span 与子 Agent 回复。
