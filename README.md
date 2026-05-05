# Knowledge Resource — 细粒度知识溯源 D&A 框架

RAG 场景下针对"改写 / 压缩 / 推理"鲁棒的细粒度知识溯源研究项目。核心方法：原子事实分解 + NLI / Sim / JSD 三信号融合 + 动态权重（D&A 框架）。

## 文档入口

- [`plan.md`](./plan.md) — 研究方案（问题、调研、技术路线、实验设计）
- [`TODO.md`](./TODO.md) — 工程落地计划（双轨：L 本地代码 / S 服务器实验）
- [`docs/`](./docs/) — 申请材料、参考文献核实、设计笔记
- [`configs/compute.yaml`](./configs/compute.yaml) — 模块运行位置路由表

## 重要说明

本地不跑任何模型推理。所有真实推理（生成 / NLI / 嵌入 / JSD）走服务器或 API。本地仅用于写代码、单测、Mock。

## 进度

- ✅ Phase 0：仓库骨架、配置、双环境、参考文献核实（待手工复核 6 条）
- ✅ Phase L1：schema、metrics、eval 脚本、decompose（Mock+LLM）、Sim/NLI 信号（Mock+真）、改写测试集（Mock 210 条）
- ✅ Phase L2：retrieval（BM25/BGE/Reranker/Mock）、generation（Mock/QwenAPI + S 轨桩）、JSD mock、fusion、tune、`Pipeline(compute_backend)`、Gradio 三色 Demo
- ⏳ Phase L→S/API 切换：等 API key / 服务器到位
- ⏳ Phase S1/S2/S3：服务器实验

`uv run pytest` 现 36 绿。

## 快速开始（uv 管理本地 Python 环境）

```bash
uv python install 3.10
uv sync                              # base + dev
uv sync --extra cpu-models           # 需要 BGE / DeBERTa CPU smoke 时再装

uv run pytest                        # 全 mock，秒级（36 passed）
uv run pytest -m slow                # 可选：CPU 真模型 smoke（BGE / Reranker / DeBERTa）
uv run pytest -m api                 # 可选：API 调用（需 env keys）

# 评估管线 dry-run
uv run python scripts/run_eval.py \
  --predictions tests/fixtures/dummy_predictions.jsonl \
  --gold        tests/fixtures/dummy_gold.jsonl \
  --level atom \
  --out results/dummy.json

# 生成改写测试集（Mock 版，3 类 × 70 条）
uv run python -m src.data.paraphrase_mock --out data/paraphrase_testset/mock.jsonl

# 启动 Gradio 三色溯源 Demo（默认 mock backend，可下拉切 api / local_gpu）
uv run python -m src.demo.gradio_app
```

## Pipeline backend

`src.attribution.pipeline.Pipeline(compute_backend=...)` 三档：

| backend | retriever | generator | decompose | sim | nli | jsd | 状态 |
|---|---|---|---|---|---|---|---|
| `mock` | MockRetriever | MockGenerator | MockDecomposer | MockSim | MockNLI | MockJSD | ✅ 默认，无依赖 |
| `api` | MockRetriever | QwenAPI (DashScope) | LLMDecomposer (DeepSeek) | BGESim | LLMJudgeNLI (GPT-4o-mini) | MockJSD | 需 env keys |
| `local_gpu` | — | QwenVLLM / LongCite | — | — | DebertaNLI | 真 JSD | ⏳ Phase S |

S 轨替换点用 `# TODO(server)` 标记，`git grep "TODO(server)"` 可快速定位。

`environment-local.yml` 已 deprecated，仅作历史参考。
