# Knowledge Resource — 细粒度知识溯源 D&A 框架

RAG 场景下针对"改写 / 压缩 / 推理"鲁棒的细粒度知识溯源研究项目。核心方法：原子事实分解 + NLI / Sim / JSD 三信号融合 + 动态权重（D&A 框架）。

## 文档入口

- [`plan.md`](./plan.md) — 研究方案（问题、调研、技术路线、实验设计）
- [`TODO.md`](./TODO.md) — 工程落地计划（双轨：L 本地代码 / S 服务器实验）
- [`docs/`](./docs/) — 申请材料、参考文献核实、设计笔记
- [`configs/compute.yaml`](./configs/compute.yaml) — 模块运行位置路由表

## 重要说明

本地不跑任何模型推理。所有真实推理（生成 / NLI / 嵌入 / JSD）走服务器或 API。本地仅用于写代码、单测、Mock。
