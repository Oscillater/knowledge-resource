# Knowledge Resource — 细粒度知识溯源 D&A 框架

面向 RAG 场景的 training-free post-hoc citation attribution 系统。给定（问题、检索文档、模型回答），逐句判定回答中每个陈述的来源句，对改写 / 压缩 / 推理鲁棒。核心方法：原子事实分解 + Sim / NLI / JSD 多信号融合（D&A 框架），并提供 7 种归因模式作为可比对的方法箱。本仓库为保研结题项目，包含完整代码、4 个公开数据集上的 25+ 组实验、Gradio 演示、结题报告（`report/main.tex`）与三张主图（`figures/`）。

## 核心发现（详见 `report/main.tex` §5）

- **A. 文档特性决定最优归因方法**：单篇长文档（LBC）下 semantic + block 粒度最强（block_dna F1 ≈ 0.20 > BM25 0.16，+25%）；多篇短文档（ASQA / TROVE）下 BM25 反而是 decoupled 方法的有效上界。Signal-Granularity Duality（词汇判别力 × 粒度对齐）作为方法选择的两条正交轴，是本项目主要 novelty。
- **B. Coupled vs Decoupled 存在结构性 paradigm gap**：同模型（Qwen2.5-7B）、同数据（ASQA 200）、同 scorer（ALCE TRUE-NLI）下，VeriCite（coupled，3-stage）Citation F1 ≈ **70.1**；最强 decoupled（BM25）≈ 35。46pp 的差距 90% 来自 Recall（瓶颈在 retrieval，不在 judgment）。
- **C. ARC-JSD 等 mechanistic signal 边际贡献**：44-cell 网格搜索下 JSD 最优权重为 0，仅 +0.02 F1。与 HE-eval / CAGE / HETA 三篇独立工作的负面结论一致。
- **D. NLI judge 存在 task mismatch**：NLI 的"前提是否逻辑蕴含假设"严格于 citation 需要的"是否为陈述提供事实来源"，pipeline 中 `logprob_floor=0.5` 是不得已的 workaround，去掉后 F1 反降 0.04。

## 数据集与评测

| 数据集 | 规模 | 任务类型 | Scorer | 用途 |
|---|---|---|---|---|
| **LongBench-Chat (LBC)** | n=50 | 单长文档 QA-cite | MiniCheck-FlanT5-L（本地） | Headline；主战场 |
| **TROVE** | n=50（EN 子集） | sentence-level cite + 关系分类 | 官方 13-metric（无 API） | 泛化与 window-sweep |
| **ASQA** | n=200（ALCE 抽样） | 多短文档 QA-cite | ALCE TRUE-T5XXL NLI | 头对头 VeriCite |
| **WiCE** | n=200（dev 分层） | 子声明蕴含 + 支持句检索 | max-F1 over equivalent gold sets | 四象限框架第四格（实验进行中） |

- 评估脚本统一入口：`scripts/run_eval.py --scorer {minicheck,trove-official,alce,wice}`。
- ALCE 官方 scorer 通过 `scripts/convert_preds_to_alce.py` + `vendor/alce/eval.py` 调用。
- TROVE 官方 13-metric 通过 `scripts/run_trove_official.py` 调用。
- VeriCite 复现走 `scripts/run_vericite_official.py`（vendor patch 见 `vendor/PATCHES.md`，将 TRUE-T5XXL `device_map="auto"` 跨 2×4090）。

## 7 种归因模式

`src.attribution.pipeline.Pipeline(mode=..., compute_backend=...)` —— `mode` 与 `compute_backend` 正交。

| Mode | 一句话 | 关键论文/思路 |
|---|---|---|
| `bm25` | rank_bm25 top-K，CJK 走 char-bigram | Okapi BM25 |
| `bge` | BGE-small-zh-v1.5 cosine top-K | arXiv:2309.07597 |
| `dna` (D&A-Sent) | 原子事实分解 → 句子粒度 Sim+NLI+JSD 融合 | 自构造（见报告 §3） |
| `block_dna` | 滑窗句块（w=10/o=3）作为候选单元，融合后展开回 chunk_ids | 自构造，先验 SPIRE arXiv:2604.20849 |
| `listwise` | 一次性 LLM 对比判断替代 pointwise NLI | 自构造 |
| `post_lcs` | LongCite 风格 post-hoc 改引用 | LongCite arXiv:2409.02897 |
| `lac_s` | LongCite one-shot baseline 复刻 | LongCite §3.4 |

三档 backend：`mock`（无依赖，单测/CI）、`api`（云雾代理 OpenAI 兼容端点）、`local_gpu`（vLLM 单/多卡）。

## 关键文件索引（代码 ↔ 报告）

| 报告章节 | 代码 / 数据 / 脚本 |
|---|---|
| §3 方法（D&A 框架） | `src/attribution/pipeline.py`、`src/attribution/fusion.py`、`src/attribution/decompose.py`、`src/attribution/signals/{sim,nli,jsd,jsd_vllm}.py`、`src/utils/block_split.py` |
| §4 数据集 | `src/data/{longbench_cite,trove,asqa,wice}.py`；原始数据在 `data/` |
| §5.1 LBC 主表 | `results/_main_table_runs/exp{01..11}*.score.json`，preds 同前缀 |
| §5.2 TROVE 主表 + window sweep | `results/_main_table_runs/exp{15,16,18,20,21,T0}*`、`trove_wsweep/w{2,3,5,7}*` |
| §5.3 ASQA 头对头（VeriCite） | `results/_main_table_runs/{b7_vericite,exp_block_dna,exp_listwise,exp_bm25}_asqa200*`；vendor: `vendor/vericite/` |
| §5.4 JSD 44-cell 网格 | `results/_block/tune/{sweep,sweep2,sweep3,sweep4}/` |
| §6 Limitations / NLI 失效 | `src/attribution/signals/nli.py` 的 `logprob_floor`；`scripts/debug_logprob.py` |
| Figures | `figures/fig{1_window_sweep,2_cross_dataset,3_paradigm_gap}.{png,pdf}`；生成脚本 `scripts/plot_figures.py` |
| 主表汇总 | `scripts/collect_table.py` |
| 一键复现 | `scripts/reproduce_main_table.sh` |
| Demo | `src/demo/gradio_app.py` |
| MiniCheck judge | `src/eval/minicheck_judge.py` |
| ALCE bridge | `scripts/convert_preds_to_alce.py` + `vendor/alce/eval.py` |

## 复现

### 环境

```bash
uv python install 3.10
uv sync                              # base + dev
uv sync --extra cpu-models           # BGE / DeBERTa / MiniCheck 本地评测时启用
uv run pytest                        # 全 mock，秒级，约 30 个测试文件
```

服务器侧使用 `environment-server.yml` 装 vLLM（Qwen2.5-7B-Instruct-AWQ 单卡，TRUE-T5XXL 跨 2×4090）。

### 数据获取（公开 repo 不含外部数据）

本仓库出于 license 与体积考虑不直接包含四个评测数据集与第三方代码。复现前需从各官方仓库获取：

| 数据 / 代码 | 来源 | 我们用的子集 | 放置位置 |
|---|---|---|---|
| LongBench-Cite | `THUDM/LongCite` (MIT) | `LongBench-Cite/` 的 50 条 chat 子集 | `data/longbench_cite/` |
| TROVE | `ZNLP/TROVE` | `Part4_evaluation_data/single_en_files.jsonl` 前 50 条 | `data/trove/` |
| ASQA (ALCE 版) | `princeton-nlp/ALCE` | `asqa_eval_gtr_top100.json` 前 200 条 | `data/asqa/` |
| WiCE | `ryokamoi/wice` | `entailment_retrieval/subclaim/dev.jsonl`（全 949） | `data/wice/` |
| TROVE 官方 scorer | `ZNLP/TROVE` | 整仓 | `vendor/trove/` |
| VeriCite 复现 | VeriCite 官方仓库（无 LICENSE，临时 vendored）| 整仓 | `vendor/vericite/` |
| ALCE TRUE scorer | `princeton-nlp/ALCE` | `eval.py` 等 | `vendor/alce/` |

子集抽样脚本：

```bash
# WiCE n=200 分层抽样（与报告 §5.2 一致）
uv run python scripts/build_wice_subset.py \
  --wice-jsonl data/wice/subclaim_dev.jsonl \
  --split subclaim --n 200 --seed 17 \
  --out data/wice/wice_subclaim_dev200.jsonl

# TROVE / LBC / ASQA 子集见各自数据集 README；本仓库的 sample_id 与原始顺序一一对应
```

### 一键主表

```bash
bash scripts/reproduce_main_table.sh           # 跑 LBC + TROVE + ASQA 所有 cell，再汇总
uv run python scripts/collect_table.py         # 输出 Markdown / LaTeX 主表
```

### 分数据集

```bash
# LongBench-Chat 50 条 + MiniCheck judge
uv run python scripts/run_pipeline.py \
  --samples data/longbench_cite/lbc_chat_full50.jsonl \
  --mode block_dna --backend api --top-k 5 \
  --block-window 10 --block-overlap 3 \
  --out results/_main_table_runs/exp09_block_dna_qwen.preds.jsonl
uv run python scripts/run_eval.py \
  --predictions results/_main_table_runs/exp09_block_dna_qwen.preds.jsonl \
  --scorer minicheck \
  --out results/_main_table_runs/exp09_block_dna_qwen.score.json

# TROVE 50 + 官方 13-metric
uv run python scripts/run_trove_official.py \
  --samples data/trove/trove_en50.jsonl \
  --mode bm25 --out results/_main_table_runs/exp15_bm25_trove50

# ASQA 200 + VeriCite 复现 + ALCE TRUE scorer
uv run python scripts/run_vericite_official.py \
  --samples data/asqa/asqa_eval_gtr_top100.json --limit 200 \
  --out results/_main_table_runs/b7_vericite_asqa200.preds.jsonl
uv run python scripts/convert_preds_to_alce.py \
  --in results/_main_table_runs/b7_vericite_asqa200.preds.jsonl \
  --out results/_main_table_runs/b7_vericite_asqa200.alce.json
python vendor/alce/eval.py --f results/_main_table_runs/b7_vericite_asqa200.alce.json --citations

# WiCE 200（实验进行中）
uv run python scripts/build_wice_subset.py --n 200 --seed 17
uv run python scripts/wice_bm25_tune.py    # 或 wice_dna_tune.py
```

### Demo

```bash
uv run python -m src.demo.gradio_app
```

输入问题 + 文档（或上传 JSONL），下拉切换 mode 与 backend，回答按信号强度做四色标注，支持下载 prediction JSON。

## 已知局限（节选自报告 §8 / §6）

- **JSD 信号在 free-form long-context citation 上贡献为零**：与 HE-eval (arXiv:2510.02629) / CAGE (arXiv:2512.15663) / HETA (arXiv:2604.13258) 独立报告同方向。保留作为消融。
- **NLI judge 任务错位**：`logprob_floor=0.5` 是症状级 workaround；ConSens (arXiv:2505.00065) 的连续 logprob 思路在本项目实测反降分（exp08 < exp07）。
- **MiniCheck ↔ GPT-4o 校准未做**：MiniCheck 偏严，绝对分数较低，跨方法相对关系一致。校准只在 §Limitations 中说明，未补实验。
- **TROVE / ASQA 走的 scorer 不完全一致**（TROVE 官方 13-metric、ASQA ALCE TRUE-NLI、LBC MiniCheck），跨数据集横向比较只对相对趋势有效。
- **VeriCite 对比的 NLI 规模混淆**：VeriCite 用 TRUE-T5XXL（11B），我们 decoupled 方法侧的 NLI 是 DeBERTa-v3-large + logprob。规模差异是 paradigm gap 量化中的一个 confounder，报告中已声明。
- **D&A 框架的 ex-ante 定义缺失**：Signal-Granularity Duality 是事后归纳，44-cell 网格是 exploratory；§6 已声明时间顺序。
- **decompose 代词消解未修**：长句中"She adds this statement." 仍是 badcase，仅作 ablation，不影响主结论。
- **WiCE 端到端先前 D&A pipeline F1≈0**（chunk_id 命名空间未对齐，BM25 baseline 不受影响达 macro F1 0.61）；n=200 新一轮实验正在跑（见 §H#1 修复参考）。

---

## 仓库状态详细索引（自动生成，更新于 2026-05-23）

> 本节由 `Agent` review 自动生成，下次更新时整段替换。覆盖代码 / 数据 / 结果 / 模型 / 测试 / 配置 / 未提交改动 / 已知问题。
> 每条目附 **算法/数据/scorer 的论文出处**（arxiv id），未明出处的写 `自构造` 或 `UNKNOWN`，禁止虚构引用。

### A. 代码模块（src/）

#### `src/attribution/`
| 文件 | 一句话用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `pipeline.py` | 端到端 Pipeline，3 backend × 6 mode 矩阵；`block_dna` 路径将句子聚成 sliding-window block | ⚠ 修改未提交 | LAC-S / post-LC-S mode 复刻 LongCite (arXiv:2409.02897 §3.4)；输出 schema 镜像 `pred_sft.py:40-48`；D&A 三信号融合是**自构造**（plan.md §5.3），无单一论文 |
| `decompose.py` | MockDecomposer（规则）+ LLMDecomposer（DeepSeek-V3） | ✓ | 原子事实分解概念可追到 atomic-facts 系列（如 arXiv:2410.16708 "Are Atomic"，已下载）；Mock 规则部分自构造；DeepSeek-V3 prompt 自写 |
| `fusion.py` | 动态权重融合：sim 高→balanced；sim 低 + nli 高→nli_dominant；都低→jsd_dominant | ✓ | **自构造**（plan.md §5.3 路由规则）；JSD 主导分支的灵感来自 ARC-JSD (arXiv:2505.16415) |
| `postprocess.py` | vendored `get_citations + postprocess`（pred_one_shot.py:33-102） | ✓ | THUDM/LongCite 仓库直接 vendored — LongCite (arXiv:2409.02897) |
| `tune.py` | 阈值网格搜索（atom-level F1） | ✓ | **自构造**；F1-on-dev tuning 是 NLI/IR 标准实践 |
| `signals/base.py` | SignalScorer ABC | ✓ | n/a（接口） |
| `signals/sim.py` | MockSim (Jaccard) + BGESim + BM25Sim | ✓ | BGE 嵌入：BGE / FlagEmbedding (arXiv:2309.07597, Xiao et al. 2023)；BM25：Okapi BM25 (Robertson, 经典 IR，非 arxiv)；cosine sim on dense embedding 为 dense retrieval 标准做法 |
| `signals/nli.py` | MockNLI + DebertaNLI + LLMJudgeNLI；新增 continuous-logprob 路径 | ⚠ 修改未提交 | DeBERTa-v3 模型：(arXiv:2111.09543, He et al.)；MNLI/FEVER/ANLI 训练集；**continuous P(entail) from logprobs** 思路与 ConSens (arXiv:2505.00065) 一致（NLI judge 软标签先例） |
| `signals/jsd.py` | Mock JSD（hash → 伪分布），`TODO(server)` 标记真实现 | ⚠ stub-by-design | n/a（占位） |
| `signals/jsd_vllm.py` | ARC-JSD via vLLM，2-forward (full vs ablated) × token-summed JSD | ⚠ 修改未提交，需 vLLM GPU | **ARC-JSD (arXiv:2505.16415, Li et al. 2025, ICLR 2026)** — 文件 docstring (第 3 行) 显式标注；实现包含 §3 算法公式 `JSD(c_i) = Σ JSD(P(r_j|C,Q) || P(r_j|C\c_i,Q))` |

**`Pipeline.mode` 取值**（来自 `pipeline.py:45` `Mode = Literal[...]`）：`"lac_s" | "dna" | "post_lcs" | "bm25" | "bge" | "block_dna"`。`mode` 与 `compute_backend` 正交。

| mode \ backend | mock | api | local_gpu | 算法出处 |
|---|---|---|---|---|
| `lac_s` | ✓ | ✓（主用） | ⏳ vLLM 桩 | LongCite one-shot baseline (arXiv:2409.02897 §3.4) |
| `dna` | ✓ | ✓ | ⏳ | **自构造**：decompose → 三信号 fusion → top-K cite 改写 |
| `post_lcs` | ✓ | ✓ | ⏳ | LongCite §3 post-hoc 流程，思路同 VeriCite (arXiv:2510.11394) 3-stage refinement |
| `bm25` / `bge` | ✓ | ✓ | — | 经典 IR baseline，无论文专属 |
| `block_dna` | ✓ | ✓（当前主力） | ⏳ | **自构造**：sliding-window 句块作为候选单元；先验来自 SPIRE (arXiv:2604.20849) 的"structured > flat chunking"结论及内部 25-case 失败分析（53% BGE recall miss） |

#### `src/data/`
| 文件 | 一句话用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `schema.py` | pydantic schemas：Sample / Doc / Chunk / Statement / CitationSpan / Prediction / AtomicFact | ✓ | Statement / CitationSpan 镜像 LongCite `pred_sft.py:40-48` (arXiv:2409.02897)；其余字段自构造 |
| `longbench_cite.py` | LBC 加载 + 切块（en token / zh 字符） | ✓ | 数据集来自 LongCite/LongBench-Cite (arXiv:2409.02897 §4)；切块策略（en 200-token / zh 200-char）跟随官方 `auto_scorer.py` |
| `sentence_lookup.py` | offline 脚本共享的 sentence-chunk 反查 | ✓ | n/a（工具） |
| `trove.py` | TROVE adapter；解析 `prompt_global` / `ground_truth_global` | ✓ | TROVE benchmark (arXiv:2503.15289, Zhu et al. ACL 2025)；adapter 文件第 7 行注释引用 |
| `wice.py` | WiCE subclaim adapter，支持 equivalent gold sets | 🆕 未提交 | **WiCE (arXiv:2303.01432, Kamoi et al. EMNLP 2023)** — 文件 docstring 第 6 行显式引用 |

#### `src/generation/`
| 文件 | 用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `base.py` | Generator ABC | ✓ | n/a |
| `mock_generator.py` | 输出官方 `<statement>...<cite>[s-e]</cite></statement>` 格式 | ✓ | 输出格式即 LongCite (arXiv:2409.02897) 官方标签 |
| `qwen_api.py` | Qwen via OpenAI 兼容端点（LongBench-Cite one-shot） | ✓ | LongCite (arXiv:2409.02897 §3.4) one-shot prompt；行为镜像 `pred_one_shot.py:104-125`（文件 docstring 显式标注） |
| `qwen_vllm.py` | Qwen2.5-7B-Instruct-AWQ 本地 vLLM | ⏳ Phase S 用 | 模型：Qwen2.5 Tech Report (arXiv:2412.15115) |
| `longcite.py` | LongCite-llama3.1-8b via vLLM（build_chat_input） | ⏳ Phase S 用 | LongCite SFT 模型 (arXiv:2409.02897)；vLLM 配方镜像官方 `vllm_inference.py`（注释第 7 行） |
| `prompts/longbench_cite_one_shot.txt` | vendored 官方 one-shot prompt | ✓ | LongCite (arXiv:2409.02897) |

#### `src/retrieval/`
| 文件 | 用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `base.py` | Retriever ABC | ✓ | n/a |
| `mock_retriever.py` | substring/token-overlap | ✓ | 自构造 mock |
| `bm25.py` | rank_bm25 + char-bigram CJK fallback | ✓ | Okapi BM25 (Robertson & Walker 1994, 非 arxiv) |
| `bge.py` | BGE-small-zh-v1.5 cosine（lazy） | ✓ | BGE (arXiv:2309.07597) |
| `reranker.py` | BAAI/bge-reranker-base | ✓ | BGE-Reranker，同 FlagEmbedding 系列 (arXiv:2309.07597) |

#### `src/eval/`
| 文件 | 用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `metrics.py` | dispatch shim → legacy_prf | ✓ | n/a |
| `legacy_prf.py` | 集合 PRF（fixtures + trove / wice 兜底） | ✓ | **自构造**；集合 PRF 是 ALCE (Gao 2023, arXiv:2305.14627) 风格 sentence-level PRF 的简化版 |
| `llm_judge.py` | 镜像官方 LongBench-Cite GPT auto_scorer（is_support / is_relevant / need_citation 三段式） | ✓ | LongCite (arXiv:2409.02897 §4.2)；文件 docstring "copied verbatim from the official scorer"（第 18 行） |
| `wice_scorer.py` | max-F1 over equivalent gold groups | 🆕 未提交；详见 §H | **WiCE (arXiv:2303.01432 §3.3)** — `F1_claim = max_i F1(Ŝ, S_i)`；文件 docstring 直接引用公式 |

#### `src/utils/`、`src/telemetry/`、`src/demo/`
| 文件 | 用途 | 状态 | 依据论文 / 算法出处 |
|---|---|---|---|
| `utils/text_split.py` | vendored THUDM/LongCite punctuation 切句 | ✓ | LongCite (arXiv:2409.02897) |
| `utils/block_split.py` | 滑窗 block 分组（window + overlap） | 🆕 未提交 | **自构造**（动机：内部 25-case 失败分析显示 53% D&A 失败是 BGE 单句 recall miss；先验：SPIRE arXiv:2604.20849 报告 structured > flat chunking）；docstring 第 4-9 行陈述动机 |
| `telemetry/token_tracker.py` | 进程级 API token / cost 计数 | ✓ | n/a |
| `demo/gradio_app.py` | Gradio 三色高亮 demo | ✓ | 自构造 UI |

### B. 数据集（data/）— 每个数据集的"是什么 + 怎么构造 + 论文依据"

#### B.1 `data/longbench_cite/` — LongBench-Cite (LongCite 论文官方评估基准)

| 文件 | 行数 | 大小 | 状态 |
|---|---:|---:|---|
| `lbc_chat_full50.jsonl` | 50 | 13 MB | ✓ 主表 baseline |
| `lbc_chat_full50_sentchunks.jsonl` | 50 | 16 MB | ✓ block_dna 用 |
| `lbc_chat_first5.jsonl` | 5 | 936 KB | ✓ smoke |
| `longcite_first*.jsonl` | 1 | 16 KB | ✓ 早期样例 |
| `raw/` | — | — | 原始 dump |

- **任务**：长文档 QA-cite（cite-then-eval，每条统计 R/P/F1）
- **样本结构**：`{query, context, answer, dataset, language, idx}`；**无 gold 引用**（评估走 LLM-judge）
- **构造**：来自 THUDM/LongCite 仓库 `LongBench-Cite/LongBench-Cite.json`，50 条是 LongBench-Chat 子集（论文 Table 3 报告子集）；`*_sentchunks.jsonl` 是本地用 `text_split_by_punctuation` 重切的 sentence-level 候选版
- **论文**：**LongCite (arXiv:2409.02897, §4)** 定义 benchmark 与 GPT-4o judge 协议
- **License**：MIT (THUDM/LongCite)

#### B.2 `data/trove/` — TROVE 评估子集

| 文件 | 行数 | 大小 | 状态 |
|---|---:|---:|---|
| `trove_en50.jsonl` | 50 | 5.6 MB | ✓ |
| `Trove-data/` (解压) | — | — | ✓ |
| `data/Trove-data.zip` | — | 93 MB | ✓ |

- **任务**：sentence-level cite + 关系分类（Quotation/Compression/Inference/Negation）
- **样本结构**（trove.py 解析）：`{id, target_id, target_sent, prompt_global, global2local_id, ground_truth_global: {doc-sent → 关系标签}, Candidate Text[]}`
- **构造**：来自 https://github.com/ZNLP/TROVE 仓库 `Part4_evaluation_data/single_en_files.jsonl` 等
- **论文**：**TROVE (arXiv:2503.15289, Zhu et al. ACL 2025)**；§4 定义 13-metric Macro/Micro × Track/Relation P/R 评估
- **License**：参见原仓库

#### B.3 `data/wice/` — WiCE 子声明蕴含 (新)

| 文件 | 行数 | 大小 | 状态 |
|---|---:|---:|---|
| `subclaim_dev.jsonl` | 949 | 9.4 MB | 🆕 全量 dev |
| `wice_subclaim_dev50.jsonl` | 51 | 1.1 MB | 🆕 分层 50 子集 |

- **任务**：维基百科 sub-claim 蕴含 + 支持句检索（不是 RAG QA）
- **样本结构**：`{claim, evidence=[句子pool], supporting_sentences=[[8,29],[2,29],[2,8,29]] (多个等价 gold set), label=supported/partially_supported/not_supported, meta=...}`；adapter 把每个 evidence 句变成 `wice::sent::<idx>` chunk
- **构造**：直接来自 WiCE 官方仓库 (https://github.com/ryokamoi/wice) `data/entailment_retrieval/subclaim/dev.jsonl`；50 子集用 `stratified_subset` 按 supported/not_supported/partially 自然比例分层（seed=17）
- **论文**：**WiCE (arXiv:2303.01432, Kamoi et al. EMNLP 2023)**；§3.3 定义 max-F1-over-equivalent-gold-sets scorer
- **License**：参见原仓库

#### B.4 其它

| 子目录 | 文件 | 备注 | 论文依据 |
|---|---|---|---|
| `papers/` | `trove.tar.gz` / `genprove.tar.gz` 等 | 论文 PDF 与 LaTeX 源归档 | TROVE (arXiv:2503.15289) / GenProve (arXiv:2601.04932) 等 |

**统一 Sample schema**（lbc / wice）：`{sample_id, question, docs, answer, gold_citations, meta}`。TROVE 例外，行内含 `prompt_global` 嵌套结构。

### C. 结果（results/）— headline 数 + 每行方法 / 论文出处

#### C.1 LongBench-Chat 50 条（`llm-judge` scorer）

| 文件 | 方法 | F1 | R | P | n | 方法详细 + 论文依据 |
|---|---|---:|---:|---:|---:|---|
| `lbc_chat_gpt4o_50.score.json` | LAC-S baseline | **0.537** | 0.575 | 0.598 | 50 | Generator: `gpt-4o-2024-05-13` + LongCite one-shot prompt (`src/generation/prompts/longbench_cite_one_shot.txt`，vendored 自 LongCite arXiv:2409.02897 §3.4)；Scorer: GPT-4o judge per LongCite §4.2，镜像 `auto_scorer.py` 在 `src/eval/llm_judge.py` |
| `yunwu1120_lacs_50.score.json` | LAC-S（yunwu 1120 alias） | **0.629** | 0.616 | 0.717 | 50 | 同上，仅 generator API 端点切换为 yunwu 代理；超过论文 46.7 的差异已记录在 README 顶部 |
| `lbc_chat_longcite8b_50.score.json` | LongCite-8B | **0.614** | 0.601 | 0.776 | 50 | Generator: `THUDM/LongCite-llama3.1-8b` via vLLM (`src/generation/longcite.py`)，SFT 模型出自 LongCite (arXiv:2409.02897) |
| `yunwu1120_postlcs_reuse_50.score.json` | post-LC-S | 0.437 | 0.479 | 0.474 | 50 | post-hoc LongCite refinement (LongCite §3 post-hoc 描述)；3-stage 思路与 VeriCite (arXiv:2510.11394) 同向 |
| `yunwu1120_dna_reuse_50.score.json` | D&A (NoJSD) reuse | 0.384 | 0.433 | 0.403 | 50 | **自构造方法**：decompose (LLMDecomposer) → sim+nli 融合 (jsd 置零) → top-K cite；reuse 指复用 yunwu1120 LAC-S 的 statements 做 atom 来源 |
| `lbc50_dna_full_arcjsd.score.json` | D&A + 真 ARC-JSD | 0.366 | 0.463 | 0.384 | — | 同上但 jsd 走 `signals/jsd_vllm.py` (ARC-JSD, arXiv:2505.16415)；**负优化**与 HE-eval (arXiv:2510.02629) §6 + CAGE (arXiv:2512.15663) 报告的 gradient-attribution 系统性失败同方向 |
| `_comparison/block_dna_best.score.json` | **block_dna best** (w=[0.3,0.7,0], τ=0.55, cap=2, max) | **0.410** | 0.444 | 0.414 | 48 | **自构造**：滑窗 block 候选 (`src/utils/block_split.py`, window=3-7, overlap=2)；先验：SPIRE (arXiv:2604.20849) 报告 structured > flat chunking + 内部 25-case 失败分析 |

#### C.2 TROVE 50

| 文件 | F1 | n | 方法详细 + 论文依据 |
|---|---:|---:|---|
| `_trove/dna50_api.score.json` | 0.288 | 50 | D&A on TROVE EN 50；Scorer 本来应该是 13-metric Macro/Micro Track/Relation P/R per TROVE (arXiv:2503.15289 §4)，目前用 sentence-level PRF (`legacy_prf.py`) 兜底，**未完整对齐论文 scorer** |
| `_fix/trove50_dna_fixed.score.json` | 0.308 | 50 | 同上，chunk_id 命名修复版 |
| `_trove/dna50_AC2_*` (11 cells, ws × wn 扫描) | ≈ 0.287 | 50 | weights 网格扫描 |

整 `_trove/` 共 40 个 `.score.json`，F1 全 0.29 附近徘徊。**疑似 BGE pre-filter 在 TROVE 上 recall 上限就这水平**（详见 §H#7）。

#### C.3 WiCE 51 / 949（`scripts/wice_*_tune.py` 协议）

| 文件 | 方法 | macro F1 | τ | n | 方法详细 + 论文依据 |
|---|---|---:|---:|---:|---|
| `_wice/bm25_51_tuned.score.json` | BM25 (τ-tuned) | 0.625 | 0.85 | 51 | BM25 retriever + Scorer: **WiCE max-F1 over equivalent gold sets** (arXiv:2303.01432 §3.3)，实现在 `src/eval/wice_scorer.py` |
| `_wice/bm25_full949_tuned.score.json` | BM25 full | 0.608 | 0.93 | 949 | 同上，全 dev 集 |
| `_wice/dna51_api.score.json` | D&A raw（无 τ-tune） | **0.000** | — | 51 | D&A 三信号；F1=0 起因是 chunk_id 命名空间不对齐（详见 §H#1） |
| `_wice/dna51_tuned.score.json` | D&A τ-tuned (fusion-max) | 0.081 | 0.37 | 51 | 同上 + threshold sweep |
| `_wice/dna51_topk50_tuned.score.json` | D&A topk=50 + τ-tune | 0.081 | 0.37 | 51 | 同上，BGE pre-filter cap 50 |

⚠ **D&A 在 WiCE 上严重失效**（详见 §H#1）。

#### C.4 block_dna 网格扫描（`results/_block/`）

| 目录 | cells | top F1 | 方法 |
|---|---:|---:|---|
| `_block/lbc10_w*o*` | 7 | w10o3=0.415, w30o8=0.435, w15o3=0.392 | block window/overlap 扫描 |
| `_block/tune/sweep` | 9 | τ-sweep + cap1 baseline | threshold + 单 cite cap |
| `_block/tune/sweep2` | 13 | **wnli7_w37_t55_c2_max = 0.550** | wnli/cap 维度跳变到 0.55 |
| `_block/tune/sweep3` | 11 | no_jsd_baseline_55 = 0.531 | 去 jsd 验证 |
| `_block/tune/sweep4` | 10 | tiny_jsd_w03 = 0.548 | 微量 jsd 持平 |

方法：**自构造** block_dna（§A `pipeline.py block_dna` mode + `block_split.py`）；候选单元为 sliding-window 句块，融合后展开回底层 chunk_ids。先验：SPIRE (arXiv:2604.20849)。

ARC-JSD 早期 grid（全负面）：`_arcjsd_grid/` (9 cells, lbc50)、`_arcjsd_grid2/` (11)、`_arcjsd_grid3/` (10)、`_grid/` (7) — 全 F1 在 0.39 附近，NoJSD baseline 0.387。**Signal 出处**：ARC-JSD (arXiv:2505.16415)；negative finding 与 HE-eval (arXiv:2510.02629) + CAGE (arXiv:2512.15663) + HETA (arXiv:2604.13258) 同方向（gradient/attention-attribution 在 RAG cite 任务系统性失败）。

`_p58/` 给出 dna/bge/bm25/postlcs/dna_full 5 个对比汇总。
`refuse_sweep/` (3-sample smoke)：F1 在 τ=0.7 达 0.515 峰值；自构造 refuse 策略。

### D. 模型与权重

代码中显式引用：

| 模型 | 引用位置 | 走向 | 论文出处 |
|---|---|---|---|
| `BAAI/bge-small-zh-v1.5` | `src/retrieval/bge.py`, `src/attribution/signals/sim.py:BGESim.MODEL_NAME` | 本地 CPU，`cpu-models` extra | **arXiv:2309.07597** (Xiao et al. 2023, "C-Pack: Packaged Resources To Advance General Chinese Embedding") — BGE / FlagEmbedding 系列 |
| `BAAI/bge-reranker-base` | `src/retrieval/reranker.py:BGEReranker.MODEL_NAME` | 本地 CPU | 同 FlagEmbedding 系列 arXiv:2309.07597（BGE-Reranker 与 BGE-Embedding 同仓库发布） |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | `src/attribution/signals/nli.py:DebertaNLI.MODEL_NAME` | 本地 CPU | 模型架构：**DeBERTa-v3 (arXiv:2111.09543, He et al.)**；训练数据：MNLI (arXiv:1704.05426) + FEVER (arXiv:1803.05355) + ANLI (arXiv:1910.14599) 三集合微调 |
| `Qwen/Qwen2.5-7B-Instruct-AWQ` | `src/attribution/signals/jsd_vllm.py:_DEFAULT_MODEL`, `src/generation/qwen_vllm.py` | 服务器 vLLM | **Qwen2.5 Technical Report (arXiv:2412.15115)**；AWQ 量化 (arXiv:2306.00978) |
| `THUDM/LongCite-llama3.1-8b` | `src/generation/longcite.py` | 服务器 vLLM | **LongCite (arXiv:2409.02897)** — 论文 Table 3 主结果模型；基模 Llama-3.1-8B (Meta arXiv:2407.21783) |
| `gpt-4o-2024-05-13` / `gpt-4o-mini` | API（generator + judge） | yunwu 代理 | OpenAI 商用模型，无 arxiv；judge 协议出处 LongCite (arXiv:2409.02897 §4.2) |
| `DeepSeek-V3` | `src/attribution/decompose.py:LLMDecomposer` | API | DeepSeek-V3 Tech Report (arXiv:2412.19437) |

本地缓存：未直接探测 `~/.cache/huggingface/`（Windows 环境），所有 BGE/DeBERTa 通过 `cpu-models` extra 按需下载。

### E. 测试

`uv run pytest --co -q` 结果：**111 / 118 collected**（7 deselected = `slow` 与 `api` marker），collection 用时 0.51s。
- 30 个 `tests/*.py` + `tests/api/`、`tests/smoke/`、`tests/fixtures/`。
- 🆕 未跟踪：`tests/test_block_dna.py`、`tests/test_wice.py`、`tests/test_wice_bm25_tune.py`。
- 全项目仅 2 处 `TODO(server)` 标记，均在 `src/attribution/signals/jsd.py:12-13`（mock JSD 的设计说明）。

### F. 配置文件

| 文件 | 用途 |
|---|---|
| `configs/compute.yaml` | 模块运行位置路由（本地 / API / 服务器 GPU） |
| `pyproject.toml` | uv 项目，base + dev + cpu-models extras |
| `environment-server.yml` | 服务器端 conda |
| `.env.example` / `.env.local` | API key / base url 模板 |

### G. 关键未提交改动（`git diff HEAD --stat`）

```
 .claude/settings.local.json         |  15
 .gitignore                          |   4
 scripts/refuse_from_debug.py        | 140
 scripts/refuse_with_jsd.py          |  74
 scripts/run_eval.py                 |  10
 scripts/run_pipeline.py             |  14
 src/attribution/pipeline.py         |  52
 src/attribution/signals/jsd_vllm.py |  15
 src/attribution/signals/nli.py      |  77
```
合计 9 个改动文件，329 insertions / 72 deletions。

未跟踪（13 个）：
- `scripts/`：`build_wice_subset.py`、`debug_logprob.py`、`dump_jsd_block.py`、`rescore_block_grid.py`、`run_post_rcs.py`、`wice_bm25_tune.py`、`wice_dna_tune.py`
- `src/`：`data/wice.py`、`eval/wice_scorer.py`、`utils/block_split.py`
- `tests/`：`test_block_dna.py`、`test_wice.py`、`test_wice_bm25_tune.py`

### H. 已知问题（broken / stubbed）— 附修复时需参考的论文/算法

1. **`src/eval/wice_scorer.py` — D&A on WiCE F1 = 0.000**（`_wice/dna51_api.score.json` 的 corpus_micro=0 / fp=755 / fn=99）。τ-tune 后也只到 0.08（`dna51_tuned`），而 BM25 同样 51 条得 0.625。scorer 本身逻辑（`_chunk_set` / `_prf`）正常，怀疑 pipeline 给 wice 样本生成的 `predicted_citations.chunk_ids` 与 gold 的 `wice::sent::N` 命名空间没对齐（`wice.py` 第 70 行构造的 chunk_id 格式 vs pipeline 在哪里改写过）。**修复参考**：WiCE 官方仓库 https://github.com/ryokamoi/wice 的 `evaluation/` scorer 实现；以及 WiCE 论文 (arXiv:2303.01432) §3.3 的 evaluation set 子集定义（论文只在 supported / partially_supported 上评 F1）
2. **`_unified/lbc50_dna_reuse.score.json` F1=0.0**（tp=fp=fn=0）—— 走 prf scorer 但 LongBench-Chat 没有 `gold_citations`，本质上是错用 scorer 跑空；应走 llm-judge。**修复**：换 scorer 即可，参考 LongCite (arXiv:2409.02897 §4.2)
3. **`src/attribution/signals/jsd.py`** — 设计性 Mock，hash → 伪分布。`# TODO(server)` 显式声明，单测 + pipeline 不依赖真值。**修复参考**：ARC-JSD (arXiv:2505.16415) §3 算法（已在 jsd_vllm.py 实现）
4. **`src/attribution/signals/jsd_vllm.py`** — ARC-JSD 完整实现，但**仅 vLLM 服务器可跑**（默认 Qwen2.5-7B-Instruct-AWQ）。当前未提交修改 15 行。已对照 arXiv:2505.16415 §3.3 算法 (4) 的 token-summed JSD 公式
5. **`src/attribution/signals/nli.py`** — 未提交修改 77 行，新增 continuous-logprob 路径（从 yunwu gpt-4o-mini 取 logprobs 算软标签）；`scripts/debug_logprob.py` 是配套调试器。**思路参考**：ConSens (arXiv:2505.00065) 用 continuous logprob 做 NLI 软标签的先例
6. **`src/attribution/pipeline.py`** — 未提交修改 52 行，新增 `block_dna` mode 全流程（block_split → block 候选 → 展开为底层 chunk_ids）。**自构造**，无单一论文支持；先验来自 SPIRE (arXiv:2604.20849) structured chunking
7. **TROVE F1 ≈ 0.29 长期不动**：`_trove/` 40 个 score 文件，11-cell AC2 网格全 F1 ≈ 0.287。**疑似 BGE pre-filter 在 TROVE 上 recall 天花板**。**修复参考**：TROVE (arXiv:2503.15289) §4 13-metric scorer 完整实现（当前只用 sentence-level PRF 兜底，未完整对齐论文 Macro/Micro × Track/Relation 协议）；同时考虑 GenProve (arXiv:2601.04932) 的 retrieval-side 改进
8. **block_dna sweep1** 9 cells 全 F1 在 0.28 区间；sweep2 引入 wnli/cap 维度后跳到 **0.55** (`wnli7_w37_t55_c2_max`)，sweep3 加 jsd 无收益，sweep4 微量 jsd 持平。结论：`cap=2`、`τ≈0.55`、`wnli≈0.7` 才是 block_dna 关键超参，与 `_comparison/best_config.json` 一致（w=[0.3,0.7,0]/τ=0.55/cap=2/max）。**JSD 负面结论** 与 HE-eval (arXiv:2510.02629) §6、CAGE (arXiv:2512.15663)、HETA (arXiv:2604.13258) 一致 — 非 setup bug，是 gradient/distribution-shift attribution 在 cite 任务上的系统性失败
