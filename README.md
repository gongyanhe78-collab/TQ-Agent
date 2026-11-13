# 气象灾害个例智能问答系统 —— 重建分支

本分支（codex/rebuild）从零重建整个后端，设计思路与功能参照基准分支（codex/evaluation-optimization）保持一致：

- 架构：意图路由 → 专用 Agent → 统一编排
- 存储：PostgreSQL（个例结构化数据与预计算指标）+ Milvus（向量）+ MinIO（图件与快照）
- 兼容链路：已确认无外部调用方，不再重建

## 资产说明（未纳入 git，请勿删除）
- `resource/`：原始 PDF（7 份），重建数据集的输入源
- `.env`：本地环境变量
- `data/document_index`、`data/document_images`、`data/image_metadata.json`：旧索引资产，重建后废弃

## 开发流程
每个模块按「对照参照分支 codex/evaluation-optimization → 重写 → 迁移测试验证 → 提交」推进。
旧代码与旧测试可在参照分支 `codex/evaluation-optimization` 查看/恢复；重建前的完整快照保留在 tag `backup/pre-rebuild-20261110`。
