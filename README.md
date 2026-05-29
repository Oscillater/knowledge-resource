# 面向大模型知识问答的知识溯源机制

> **D&A (Decompose & Attribute)：一个用于 training-free post-hoc citation attribution 的统一框架与方法选择研究**

## 摘要

检索增强生成（RAG）系统的输出通常缺乏对源文档的显式引用。本项目构建了一个面向已固定 LLM 输出的细粒度溯源系统 **D&A 框架**，并以此为载体研究一个更前置的问题——**在给定文档场景下，应当如何选择溯源方法**。在四个文档特性差异显著的公开基准（LongBench-Cite、TROVE、ASQA、WiCE）上的 controlled 对比表明：

- **A.** 不存在跨场景的通用最优纯后标注方法；最优方法由"词汇判别力 $\times$ 粒度对齐"两个正交维度共同决定。
- **B.** 重生成式 P-Cite 与纯后标注 P-Cite 之间存在结构性的范式差距，且瓶颈位于检索召回环节。
- **C.** 一阶模型内部归因信号（ARC-JSD）在细粒度溯源任务中边际贡献接近零；两阶段约 30 组配置扫描与多篇独立工作的结论方向一致。
- **D.** NLI 模型的"逻辑蕴含"判断与溯源所需的"事实支撑"判断存在 task mismatch，是 NLI-based 方法在溯源任务上偏低的根本原因之一。

完整论证、实验设计、消融与负面发现详见结题报告 PDF（独立发布，本仓库不分发其 LaTeX 源码与图表）。

## 仓库内容

```
src/
  attribution/              D&A 框架核心实现
    pipeline.py             端到端 Pipeline（7 种归因模式）
    fusion.py               动态权重融合（balanced / NLI-dominant / JSD-dominant 三档路由）
    decompose.py            原子事实分解
    signals/                Sim (BM25/BGE) / NLI / JSD 三类信号
  data/                     LongBench-Cite / TROVE / ASQA / WiCE 数据 adapter
  eval/                     MiniCheck judge / WiCE scorer 等
  generation/               Qwen / LongCite vLLM + API 生成器
  retrieval/                BM25 / BGE / Reranker
  utils/block_split.py      Block-DNA 滑窗句块构造
  demo/gradio_app.py        交互式溯源 demo（含 Replay 离线缓存模式）
scripts/
  collect_table.py          从 results/_main_table/ 汇总 headline 表（直接拿表，无需 GPU）
  run_pipeline.py           推理入口
  run_eval.py               评测入口（MiniCheck / ALCE / TROVE 官方 scorer）
  run_trove_official.py     TROVE 官方 13-metric 桥接
  run_vericite_official.py  VeriCite 复现
  plot_figures.py           生成报告图
  build_demo_cache.py       从 results/_main_table_runs/ 离线烘焙 demo 缓存
results/                    主表 / 消融 / WiCE / TROVE 的 preds + score（白名单子集，约 25 MB）
  _main_table/              已打分的 *.score.json，collect_table.py 直接读
  _main_table_runs/         主表各 cell 的 preds + debug JSONL，供 demo Replay 与再打分
tests/                      pytest 测试套件（mock backend，约 30 个文件）
```

## 七种归因模式

`Pipeline(mode=..., compute_backend=...)`，`mode` 与 `compute_backend` 正交。

| Mode | 一句话描述 | 关键文献 |
|---|---|---|
| `bm25` | rank_bm25 top-K，CJK 走 char-bigram | Okapi BM25 |
| `bge` | BGE 嵌入余弦相似度 top-K | arXiv:2309.07597 |
| `dna` (D&A-Sent) | 原子分解 → 句子粒度 Sim+NLI+JSD 融合 | 本项目 |
| `block_dna` | 滑窗句块 ($w$=10, $o$=3) 作为候选单元 | 本项目；先验 arXiv:2604.20849 |
| `listwise` | 一次性 LLM 对比判断替代 pointwise NLI | 本项目 |
| `post_lcs` | LongCite 风格 post-hoc 引用改写 | arXiv:2409.02897 |
| `lac_s` | LongCite one-shot baseline 复刻 | arXiv:2409.02897 §3.4 |

三档 compute backend：`mock`（无依赖，CI 用）、`api`（OpenAI 兼容端点）、`local_gpu`（vLLM）。

## 环境与安装

```bash
uv python install 3.10
uv sync                              # base + dev
uv sync --extra cpu-models           # 启用 BGE / DeBERTa / MiniCheck
uv run pytest                        # 全 mock，秒级
```

服务器侧使用 `environment-server.yml` 装 vLLM（Qwen2.5-7B-Instruct-AWQ 单卡，TRUE-T5-XXL 跨 2×4090）。API 凭据见 `.env.example` 模板，复制为 `.env.local` 并填入实际值。

## 数据集与外部代码

本仓库不直接包含外部数据集与第三方代码，需从各官方仓库获取：

| 数据 / 代码 | 来源 | 子集 | 放置位置 | License |
|---|---|---|---|---|
| LongBench-Cite | [THUDM/LongCite](https://github.com/THUDM/LongCite) | 50 条 chat 子集 | `data/longbench_cite/` | MIT |
| TROVE | [ZNLP/TROVE](https://github.com/ZNLP/TROVE) | EN 50 条 | `data/trove/` | 见原仓库 |
| ASQA (ALCE 版) | [princeton-nlp/ALCE](https://github.com/princeton-nlp/ALCE) | 200 条 | `data/asqa/` | 见原仓库 |
| WiCE | [ryokamoi/wice](https://github.com/ryokamoi/wice) | subclaim/dev 全 949 + 分层 200 子集 | `data/wice/` | CC-BY-SA / ODC-BY / MIT |
| TROVE 官方 scorer | 同 TROVE | 整仓 | `vendor/trove/` | 见原仓库 |
| VeriCite 复现 | VeriCite 官方仓库 | 整仓 | `vendor/vericite/` | 见原仓库 |
| ALCE TRUE scorer | 同 ALCE | `eval.py` 等 | `vendor/alce/` | 见原仓库 |

WiCE 子集分层抽样：
```bash
uv run python scripts/build_wice_subset.py \
  --wice-jsonl data/wice/subclaim_dev.jsonl \
  --split subclaim --n 200 --seed 17 \
  --out data/wice/wice_subclaim_dev200.jsonl
```

## 复现主要结果

### 直接拿表（无需 GPU / API，秒级）

主表所需的 `*.score.json` 已经 commit 在 `results/_main_table/` 与 `results/_wice/`（已打分的中间产物）。运行：

```bash
# 报告 §5.1 主结果四张表（LBC / TROVE / ASQA / WiCE）
uv run python scripts/collect_table.py \
  --results-dir results/_main_table results/_wice \
  --out results/_main_table/headline_table.md

# 报告 §5.6 表 tab:ablation（Block-DNA 在 LBC 上的消融，n=49）
uv run python scripts/collect_table.py \
  --results-dir results/_main_table/lbc_chat --exclude='' \
  --out results/_main_table/ablation_table.md

# 报告 §5.4 表 tab:jsd_sweep3（JSD 权重网格阶段一，LBC n=9）
uv run python scripts/collect_table.py \
  --results-dir results/_block/tune/sweep3 --exclude='' \
  --out results/_main_table/jsd_sweep3_table.md

# 报告 §5.4 表 tab:jsd_sweep4（JSD 微小权重 × 归一化阶段二，LBC n=9）
uv run python scripts/collect_table.py \
  --results-dir results/_block/tune/sweep4 --exclude='' \
  --out results/_main_table/jsd_sweep4_table.md
```

四张 Markdown 输出中的 F1 与报告 §5 中的所有数字一一对应（含 §5.1 主结果四数据集、§5.4 两阶段 JSD 扫描、§5.6 消融）。`collect_table.py` 默认 `--exclude` 过滤了调参 sweep / smoke / ablation 等非 headline cell；副表脚本通过 `--exclude=''` 关闭过滤拉全部 cell。

### 从零跑某个单 cell（需 data/ 与对应 backend）

```bash
# LongBench-Cite + MiniCheck judge
uv run python scripts/run_pipeline.py \
  --samples data/longbench_cite/lbc_chat_full50.jsonl \
  --mode block_dna --backend api --top-k 5 \
  --block-window 10 --block-overlap 3 \
  --out results/lbc_block_dna.preds.jsonl
uv run python scripts/run_eval.py \
  --predictions results/lbc_block_dna.preds.jsonl \
  --scorer minicheck \
  --out results/lbc_block_dna.score.json

# TROVE + 官方 13-metric
uv run python scripts/run_trove_official.py \
  --samples data/trove/trove_en50.jsonl \
  --mode bm25 --out results/trove_bm25

# ASQA + VeriCite 复现 + ALCE TRUE scorer
uv run python scripts/run_vericite_official.py \
  --samples data/asqa/asqa_eval_gtr_top100.json --limit 200 \
  --out results/vericite_asqa200.preds.jsonl
uv run python scripts/convert_preds_to_alce.py \
  --in results/vericite_asqa200.preds.jsonl \
  --out results/vericite_asqa200.alce.json
python vendor/alce/eval.py --f results/vericite_asqa200.alce.json --citations

# WiCE 200
uv run python scripts/wice_bm25_tune.py \
  --wice-jsonl data/wice/wice_subclaim_dev200_raw.jsonl --split subclaim \
  --out results/wice_bm25.score.json
```

### Demo

启动 Gradio 交互界面：

```bash
uv run python -m src.demo.gradio_app
# 浏览器打开 http://127.0.0.1:7860/
```

界面顶部「**后端**」二选一：

| 后端 | 用途 | 依赖 |
|---|---|---|
| **缓存** | 读已跑好的结果（毫秒级） | 无；下方 Examples 里的预制样本可用 |
| **实时推理** | 真跑一次 pipeline（5s – 10min，取决于 mode） | API key + 模型名（见下） |

Mode 下拉根据后端动态过滤：
- 缓存模式下只列出当前样本有缓存的 mode（lbc_1 / lbc_3 均有 `block_dna` / `dna` / `bm25` / `bge` 四种缓存）
- 实时推理模式列出全部 7 种归因 mode

#### 实时推理的环境变量

切到「实时推理」后会展开 6 个输入框，对应这些环境变量；可以填进 UI 单次覆盖，也可以启动前 `export` 永久生效：

| 环境变量 | 用途 | 默认 | 哪些 mode 需要 |
|---|---|---|---|
| `YUNWU_API_KEY` | OpenAI 兼容端点 key（必填） | — | 所有 mode（生成答案） |
| `YUNWU_BASE_URL` | 端点 URL | `https://yunwu.ai/v1`（UI 已预填） | 所有 mode |
| `QWEN_API_MODEL` | 生成模型 | `qwen2.5-7b-instruct` | 所有 mode |
| `DECOMPOSE_MODEL` | 原子分解 LLM | `deepseek-chat` | 仅 `dna` / `block_dna` |
| `NLI_MODEL` | NLI 判别 LLM（留空则下载本地 DeBERTa-v3 ≈ 280MB） | `gpt-4o-mini` | 仅 `dna` / `block_dna` |
| `HF_ENDPOINT` | HuggingFace 镜像 | `https://hf-mirror.com` | 任何需要本地 HF 模型时 |

#### 各 mode 的 API 开销

- `bm25` / `bge`：**1 次 generator call**（生成答案），剩下都是本地词法 / 嵌入计算 → 适合"通 pipeline 测试"
- `dna` / `block_dna`：generator + N 次 decompose + M×N 次 NLI 判别 → 大文档（如 lbc_1 42 chunks）可能上千次 API 调用，需要几分钟，对应 cost 也明显高
- `lac_s` / `post_lcs` / `block_listwise`：1 次 generator call + 视 mode 而定的后处理 LLM 调用

#### 演示缓存

`src/demo/cache/` 默认 `.gitignore`，clone 后需要先生成（依赖 `results/_main_table_runs/` 里已 commit 的 preds，**不需要重跑实验**）：

```bash
uv run python scripts/build_demo_cache.py
```

会从主表 cell 的 preds 离线烘焙 2 sample × 4 mode = 8 个缓存文件（~1.4 MB）。`block_dna` 缓存含完整 sim/nli/jsd 三信号 hover；`bm25` / `bge` / `dna` 是单信号 / 无 debug 数据的 mode，缓存里只展示 statement + cite 配对。

## 已知局限

详见报告 §8。简述：

- 四个数据集使用各自官方 scorer（MiniCheck / TROVE 13-metric / ALCE TRUE / WiCE max-F1），跨数据集绝对分数不可直接对比，本报告的核心论证基于数据集内方法间的相对排名。
- VeriCite 使用 TRUE-T5-XXL（11B）作 NLI 验证器，本项目纯后标注侧使用 MiniCheck-FlanT5-Large（770M）；范式差距量化中存在 NLI 规模混杂，已在 §8 中声明。
- ARC-JSD 信号扫描在 LBC 9 条子集 + MiniCheck judge 上完成，未在 $n=50$ 完整集上独立复扫；结论方向由 §5.4 主消融在 $n=50$ 反向验证。
- "Signal-Granularity Duality"为事后归纳的经验性框架，非 ex-ante 提出的形式化理论。

## 许可证

代码以 MIT License 开源（见 LICENSE 文件）。

外部数据集与第三方代码的版权与 license 归各自原作者；本项目仅给出获取脚本与桥接代码，不重新分发任何外部数据。
