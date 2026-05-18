# Knowledge Resource — 细粒度知识溯源 D&A 框架

RAG 场景下针对"改写 / 压缩 / 推理"鲁棒的细粒度知识溯源研究项目。核心方法：原子事实分解 + NLI / Sim / JSD 三信号融合 + 动态权重（D&A 框架）。

## 文档入口

- [`plan.md`](./plan.md) — 研究方案（问题、调研、技术路线、实验设计）
- [`TODO.md`](./TODO.md) — 工程落地计划（双轨：L 本地代码 / S 服务器实验）
- [`docs/`](./docs/) — 申请材料、参考文献核实、设计笔记
  - [`docs/longcite-strategies.md`](./docs/longcite-strategies.md) — 论文 9 种 LQAC strategy 全梳理 + 云雾可跑性对比
- [`configs/compute.yaml`](./configs/compute.yaml) — 模块运行位置路由表

## 重要说明

本地不跑任何模型推理。所有真实推理（生成 / NLI / 嵌入 / JSD）走服务器或 API。本地仅用于写代码、单测、Mock。

## 进度

- ✅ Phase 0：仓库骨架、配置、双环境、参考文献核实（待手工复核 6 条）
- ✅ Phase L1：schema、metrics、eval 脚本、decompose（Mock+LLM）、Sim/NLI 信号（Mock+真）、改写测试集（Mock 210 条）
- ✅ Phase L2：retrieval（BM25/BGE/Reranker/Mock）、generation（Mock/QwenAPI + S 轨桩）、JSD mock、fusion、tune、`Pipeline(compute_backend)`、Gradio 三色 Demo
- ✅ API 接通（云雾代理）+ token 计数 + smoke 通
- ✅ 服务器代码部署 + `uv sync` + 测试全绿 + API smoke 跑通
- ✅ **本地切到 LongBench-Cite**：`parse_longbench_cite_record` / `load_longbench_cite`（en token / zh 字符切块）+ `src/eval/llm_judge.py`（镜像官方 GPT auto-scorer）
- ✅ **Prediction 格式对齐官方**：`Statement / CitationSpan` 镜像 `pred_sft.py:40-48`；`postprocess` + `text_split_by_punctuation` vendored 自 THUDM/LongCite
- ✅ **One-shot LAC-S baseline 复现**（2026-05-07）：`QwenAPIGenerator` 用 `one_shot_prompt.txt`；pipeline `api` 分支跳 retriever 走全 context
  - 50 条 longbench-chat × `gpt-4o-2024-05-13` × **GPT-4o judge** R/P/F1 = 52.3 / 58.0 / **53.2**（论文行 46.7 / 53.5 / **46.7**，+6.5 F1）
  - 换 mini judge ΔF1 = 0.005 → judge 不是 +6.5 来源；最可能是 `gpt-4o-2024-05-13` alias 静默更新或数据版本差异（不可控，已记录）
- ✅ **论文 LQAC strategy 全梳理**：[`docs/longcite-strategies.md`](./docs/longcite-strategies.md)（含附录 A: R/P/F1 三段式计算公式）
- ❌ **不跑全量 1000 条**（决定于 2026-05-07）：50 条已严格压过论文行；预算（已用 17 / 200 令牌）和方法迭代空间更值得留给 D&A
- ✅ **Phase L3 D&A 上线 + threshold sweep**（2026-05-08）：mode="dna" 接线、修了 selected 排序 bug、`scripts/refuse_from_debug.py` offline 重融合工具。**3 条 longbench-chat smoke：D&A F1=0.515 vs LAC-S 0.532（持平）**，结构性赢不了 LAC-S（论文该对标的是 post-LC-S 57.3，已同档）。决定不跑 50 条
- ⏳ **Phase L4：LLMParaphraser 真改写测试集 + D&A 鲁棒性对决**（当前主战场）—— D&A 卖点唯一本地可验路径，`claude-3-5-sonnet-20240620` 反闭环、~¥40 预算
- ⏳ Phase S2/S3：JSD 真实现（必须服务器）+ 完整消融

`uv run pytest` 现全绿（base + 18 个测试文件）。

## 数据集说明（重要）

本项目主表评估用 **`LongBench-Cite.json`（1000 条，44MB）**，来自 `THUDM/LongCite` 官方 GitHub 仓库 `LongBench-Cite/LongBench-Cite.json` 路径。字段：`query / context / answer / dataset / language / idx`，**无 gold 引用** —— 评估走 GPT 三段式 LLM-judge（`src/eval/llm_judge.py` 镜像官方 `auto_scorer.py`）。

加载：`src.data.longbench_cite.load_longbench_cite(path, limit=None, datasets=None)`，返回 `Sample` 列表，`sample_id = f"{dataset}::{idx}"` 便于按子集聚合；中文 context 走字符滑窗切块（200 字符 / 块），英文走 whitespace token 切块（200 token / 块）。

评估：`uv run python scripts/run_eval.py --predictions <preds.jsonl> --scorer llm-judge --out results/lbc.json`（自包含；不再需要 `--gold` / `--atom-texts`）

**注意区分两个名字相近但完全不同的数据集**：
- `LongBench-Cite.json`（**评估基准，1000 条**）— 我们用这个跑主表
- `zai-org/LongCite-45k`（SFT **训练集**，14GB）— 我们**不需要**，下载它是误判

## 快速开始（uv 管理本地 Python 环境）

```bash
uv python install 3.10
uv sync                              # base + dev
uv sync --extra cpu-models           # 需要 BGE / DeBERTa CPU smoke 时再装

uv run pytest                        # 全 mock，秒级
uv run pytest -m slow                # 可选：CPU 真模型 smoke（BGE / Reranker / DeBERTa）
uv run pytest -m api                 # 可选：API 调用（需 env keys）

# LongBench-Cite 主表评估（LAC-S baseline）
uv run python scripts/run_pipeline.py \
  --samples data/longbench_cite/lbc_chat_full50.jsonl \
  --backend api --top-k 5 \
  --out results/lbc_chat_gpt4o_50.preds.jsonl --continue-on-error

uv run python scripts/run_eval.py \
  --predictions results/lbc_chat_gpt4o_50.preds.jsonl \
  --scorer llm-judge \
  --out results/lbc_chat_gpt4o_50.score.json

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
| `api` | 跳过（全 context） | QwenAPIGenerator (LAC-S one-shot) | LLMDecomposer | BGESim | LLMJudgeNLI (GPT-4o-2024-05-13) | MockJSD | 需 env keys |
| `local_gpu` | — | QwenVLLM / LongCite | — | — | DebertaNLI | 真 JSD | ⏳ Phase S |

`api` 分支当前为 LAC-S baseline 复现路径（不走 retriever，整篇 context 喂 generator）；D&A 走 retriever + 三信号融合的路径在 mock backend 已通，等 Phase S2 接到 `api` / `local_gpu`。

S 轨替换点用 `# TODO(server)` 标记，`git grep "TODO(server)"` 可快速定位。

`environment-local.yml` 已 deprecated，仅作历史参考。
