"""运行期多智能体层：Supervisor 主 Agent、存储子 Agent 与智能匹配子 Agent。

按 Agent 划分目录：
- supervisor/  主 Agent（单独文件夹，后期配置/策略可继续放这里）
- pg_agent/    PostgreSQL 结构化检索子 Agent
- milvus_agent/ Milvus 文本混合检索子 Agent
- object_agent/ 对象存储图件装配子 Agent（纯规则）
- protocol/    A2A 进程内消息协议（Task / Result / Status）
- tools/       确定性工具层（暴露给子 Agent 调用）
- harness/     Deep Agents 运行时适配
- smart_case_match/  相似个例匹配子 Agent（独立只读管线，固定 top3）
"""
