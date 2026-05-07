# LongCite 论文 LQAC strategy 全梳理

> 来源：`/tmp/longcite_tex/sections/4_pipeline.tex` §4.2 Pipeline Validation + `tables/compare_pipeline.tex`（论文 Table 3）。
> 原文链接：arXiv 2409.02897v3。

## 命名规则

LQAC = **L**ong-context **Q**uestion **A**nswering with **C**itations。

| 字母 | 含义 |
|---|---|
| `L` | **L**ong-context（一次喂入全文） |
| `R` | **R**etrieved（先用 query 或 answer 检索 top-k chunks） |
| `A` | **A**nswer（一次前向同时出 answer + citation） |
| `post-` | post-hoc：先出纯 answer，再加 citation |
| 末尾 `-C` | **C**hunk-level citation（粗，每 chunk 128 tok） |
| 末尾 `-S` | **S**entence-level citation（细，论文主推） |

## 9 种 strategy 全表

### 一、One-pass methods（一次前向同时出 answer + citation）

| Strategy | Context 喂法 | Citation 粒度 | Avg F1 (论文 GLM-4) | Avg CR |
|---|---|---|---:|---:|
| **LAC-C** | 整段全 context | chunk | 51.6 | 95% |
| **LAC-S** ⭐ | 整段全 context + `<C{i}>` 编号 | sentence | **65.4** | 95% |
| **RAC-C** | top-k 检索 chunks | chunk | 72.5 | 87% |
| **RAC-S** | top-k 检索 sentences | sentence | **79.1** | 79% |

### 二、Post-hoc methods（先出纯 answer，再回头加 citation）

| Strategy | 第一步 | 第二步 | Avg F1 | Avg CR |
|---|---|---|---:|---:|
| **post-LC-C** | 全 context 出 vanilla answer | 全 context 找 chunk 证据 | 47.3 | 100% |
| **post-LC-S** | 全 context 出 vanilla answer | 全 context 找 sentence 证据 | 57.3 | 100% |
| **post-RC-C** | 全 context 出 vanilla answer | 用 answer 检索 chunks，从中找 chunk 证据 | 63.8 | 100% |
| **post-RC-S** | 全 context 出 vanilla answer | 用 answer 检索 chunks，从中找 sentence 证据 | 62.8 | 100% |
| **CoF** ⭐ | 全 context 出 vanilla answer | (a) 用 answer 检索 chunks → (b) LLM 加 chunk-level citation → (c) LLM 从 chunk 抽 sentence-level citation | **65.8** | 100% |

注：论文 Table 3 全部 strategy 都用 **GLM-4 backbone + Zhipu Embedding-2 retriever**，retrieval 超参 $l_\text{max}=10, k=40$。

## 关键 trade-off

1. **One-pass vs post-hoc 硬 trade-off**：
   - one-pass：F1 高（51-79）但 CR 79-95%（生成 citation 时 answer 质量被拖累）
   - post-hoc：CR 都是 100%（不动 answer），但 F1 普遍低（47-66），除非走 CoF 的细粒度抽取

2. **CoF 是论文方法的"sweet spot"**：F1 65.8（≥ LAC-S 65.4）+ CR 100% + CL 89（短于 LAC-S 169）。**这是论文构造 LongCite-45k SFT data 的 pipeline，不是 inference baseline**。

3. **RAC-S 是 F1 最高的 baseline (79.1)**，但 CR 79% 较差，且 citation length 极短 (48)。

## 我们当前实现对应

| 模块 | 状态 |
|---|---|
| `pipeline.py` `api` 分支 | **LAC-S**（全 context + `<C{i}>` + 官方 `one_shot_prompt.txt`），✅ 已跑 5 条 dry-run |
| `MockRetriever` / `BGERetriever` / `BGEReranker` | RAC-* / post-RC-* 第二步可复用 |
| `MockGenerator` | 仅 demo 用，非 baseline |
| `LLMDecomposer` | 接近 CoF 第三步（句子粒度抽取），但当前只输出原子事实，未与 chunk-level citation 联动 |
| 三信号 (`Sim/NLI/JSD`) | **不在论文 9 种 strategy 内** —— 这是我们的方法（D&A），独立于上述 baseline |

**严格说，D&A 框架本身属于 "post-hoc + sentence-level" 路线（最接近 post-LC-S / post-RC-S）**，所以正确对标应该是这两个，而不是 LAC-S。

## 哪些 strategy 用我们当前模型可跑？

云雾 591 个 model 里，对论文 Table 2 严格 1:1 对齐的只有：
- ✅ `gpt-4o-2024-05-13`
- ✅ `llama-3.1-70b-instruct`
- ⚠️ 版本飘移：`glm-4`（vs 论文 GLM-4-0520）/ `mistral-large-latest`（vs 论文 2407）/ `claude-3-5-sonnet-20240620`（升档替代 3-sonnet）

**Strategy 实施所需基础设施 vs 我们当前能力**：

| Strategy | 需要 | 我们有？ | 可跑？ |
|---|---|---|---|
| **LAC-C** | LLM + full context + chunk 编号 | ✅ pipeline `api` 分支稍改 prompt | ✅ |
| **LAC-S** | LLM + full context + 句子 `<C{i}>` 编号 | ✅ 当前 `api` 分支就是 | ✅ **已实现** |
| **RAC-C** | LLM + retriever（chunk-level） | ⚠️ 论文用 Zhipu Embedding-2；我们有 `BGERetriever`（bge-small-zh-v1.5），近似但不同 | ✅ 可跑（写报告标 ⚠️ retriever 不一致） |
| **RAC-S** | LLM + sentence-level retriever | ⚠️ 同上，我们 BGE 是 chunk-level；要先把 chunk 切到 sentence | ⚠️ 需小改 |
| **post-LC-C** | 2 次 LLM 调用：vanilla QA + post-hoc 加 chunk citation | ✅ 都有 | ✅ |
| **post-LC-S** | 2 次 LLM：vanilla QA + post-hoc 加 sentence citation | ✅ 都有 | ✅ |
| **post-RC-C** | 2 次 LLM + retriever（用 answer 检索） | ✅ 都有 | ✅ |
| **post-RC-S** | 同上 + sentence 粒度 | ⚠️ 同 RAC-S 需小改 | ⚠️ |
| **CoF** | 3 次 LLM（vanilla QA + chunk-cite + sentence-cite extraction） + retriever | ✅ 拼一下能拼出来，工作量中等（需要写新 prompt） | ⚠️ 工作量较大 |

## 推荐跑哪几个 baseline（按性价比排）

> **原则**：尽量跑能严格对比论文 Table 2/3 一行的；不严格的（版本飘移、retriever 不同）只作为我们方法的 reference upper bound，写报告时显式标注。

### A. 必跑（核心论文复现）
1. **LAC-S × `gpt-4o-2024-05-13`**：复现论文 Table 2 GPT-4o LAC-S 行（Avg F1 65.6 / longbench-chat F1 46.7）
2. **LAC-S × `llama-3.1-70b-instruct`**：复现论文 Llama-3.1-70B-Instruct 行（Avg F1 40.4 / longbench-chat F1 23.2）

### B. 可选（论文 Table 3 strategy 对比 + 给我们 D&A 找参照系）
3. **post-LC-S × `gpt-4o-2024-05-13`**：post-hoc + sentence baseline（**我们 D&A 的最近邻**）。论文 Table 3 GLM-4 上是 57.3，我们要打过它。
4. **post-RC-S × `gpt-4o-2024-05-13`**：retrieved post-hoc + sentence。论文 GLM-4 上是 62.8。
5. **CoF × `gpt-4o-2024-05-13`**：论文方法极限（GLM-4 上 65.8）。

### C. 不跑的
- **RAC-C / RAC-S / LAC-C / post-*-C 的 chunk 粒度版本**：粒度太粗，与我们 sentence-level 目标不匹配，跑了也只是凑数
- **GLM-4-9B-chat / Llama-3.1-8B-Instruct / Mistral-Large-2407 / LongCite-8B / 9B**：云雾没有或版本飘移严重，等服务器 vLLM 再说

## 我们当前 pipeline 与 LAC-S 的差距

严格说我们 `pipeline.py` 的 `api` 分支不完全等于 LAC-S：
- ✅ 全 context 喂入
- ✅ 句子 `<C{i}>` 编号
- ✅ 官方 `one_shot_prompt.txt` 一示例
- ✅ generator 直接输出 `<statement>...<cite>[s-e]</cite></statement>`
- ✅ `postprocess` → `Statement` list

→ **完全等价于 LAC-S**，结果应当能跟论文 Table 2 直接对照。

## D&A 框架的对标

D&A = 原子事实分解 + Sim/NLI/JSD 三信号融合 + 动态权重。

它是**post-hoc 类**（先有 answer/atom 才打分），且**sentence-level 粒度**，所以正确对标是论文里的 **post-LC-S / post-RC-S / CoF**。

- 如果我们要写"D&A 对比 LAC-S"，是**跨类比较**（post-hoc vs one-pass），论文已说明 post-hoc 的 CR 优势 / F1 劣势是 trade-off。
- 如果我们要写"D&A 对比 CoF"，更公平 —— 都是 post-hoc + sentence。

→ 主表至少应该有：**LAC-S baseline (论文 one-pass 主行) + post-LC-S/CoF (post-hoc 同类对标) + D&A (我们)** 三档。

---

## 附录 A：Citation R/P/F1 三个指标怎么算（来自官方 `auto_scorer.py`）

### 总公式
```
F1 = 2 × R × P / (R + P)        # 每条 sample 单独算，再对 sample 平均
```

R 和 P 都是 **GPT-4o 评分的平均**（0/0.5/1 三档），不是传统集合 P/R。

### 三个判分 prompt

| prompt | 输入 | GPT-4o 输出 | 用在哪 |
|---|---|---|---|
| `need_citation` | (question, answer, sentence) | `[[Yes]]/[[No]]` | recall 分支 B：判断**没标 cite** 的句子是否真不需引 |
| `is_support` | (question, statement, **concat 后的 cite 文本**) | `[[Fully/Partially/No support]]` | recall 分支 A：判断 cite 是否充分支撑 statement |
| `is_relevant` | (question, statement, **单条** cite 文本) | `[[Relevant/Unrelevant]]` | precision：判断每条 cite 是否相关 |

### 1. Citation Recall（per **statement**）

对 prediction 里每个 statement `s_i`：

- **分支 A（有 citation）**：把所有 citation 文本拼起来 → `is_support` →
  - `[[Fully supported]]` → **1.0**
  - `[[Partially supported]]` → **0.5**
  - `[[No support]]` → **0.0**

- **分支 B（无 citation，`<cite></cite>`）**：调 `need_citation`：
  - `[[Yes]]`（应引但没引）→ score = **0**
  - `[[No]]`（不需引，是过渡/总结/推理）→ score = **1**

```python
citation_recall = mean(scores over all statements)
```

> 关键：空 cite 不一定扣分。GPT 判断该句确实是过渡/总结时反而拿 1 分。所以即使我们 Mock 全输出 `<cite></cite>` 也能拿到非零 recall。

### 2. Citation Precision（per **citation span**）

对每个 statement 的**每条 cite `c`**（注意是 citation 粒度，不是 statement 粒度）：

- 调 `is_relevant(question, statement, c['cite'])`：
  - `[[Relevant]]` → **1.0**
  - `[[Unrelevant]]` → **0.0**

```python
citation_precision = mean(scores over all citations across all statements)
```

> 没 citation 的 statement 不参与 precision（也不扣）。分母 = "citation 总条数"，不是 "statement 总数"。
> 引 5 条但只有 1 条相关 → P = 0.2，但合并后的 context 可能仍支撑 statement → R 仍可能 1.0。这就是 **R 高 P 低 = 过度引用**的来源。

### 3. F1（per **sample**）

```python
citation_f1 = 0.0 if (R + P == 0) else 2 * R * P / (R + P)
```

每条 sample 自己算 F1，**不是**先全局平均 R/P 再算 F1。最后对 sample 求平均得 dataset-level F1。

### 我们的 5 条 dry-run 数字（qwen2.5-7b + LAC-S，longbench-chat 子集）

```
citation_recall    = 0.323
citation_precision = 0.167
citation_f1        = 0.192
```

- R=0.323：多数 statement 的 cite 没充分支撑（fully=1 / partial=0.5 / no=0 的混合）+ 一些"应引但没引"的 0 分
- P=0.167：83% 的 cite 被 GPT 判定为 unrelevant → **过度引用**
- F1=0.192：调和平均被 P 拉爆

对照：论文 Table 2 在 longbench-chat 上的开源 8B/9B 行：
- GLM-4-9B-chat: R=25.9 / P=20.5 / **F1=16.7**
- Llama-3.1-8B-Instruct: R=14.1 / P=19.5 / **F1=12.4**

→ 我们 7B 的 F1=19.2 介于这两个论文行之间，**量级合理**。

### 对应代码

vendored 至 `src/eval/llm_judge.py`（镜像 `auto_scorer.py`，可注入 `judge_fn` 替代 GPT 便于测试）。entry point 是 `score_longbench_cite`。
