# 实习课题开展计划书

## 一、问题分析与范围界定

### 研究问题

大模型在知识问答场景生成回答时，用户无法判断回答内容的来源是否可靠。现有溯源方法在面对改写、压缩、推理等语义变换时准确率显著下降。本课题聚焦**检索文档与生成回答之间的细粒度知识溯源**，主要研究当生成内容对原文进行改写或压缩时，如何准确溯源到源文档片段这一问题。


## 二、初步调研结果

### 2.1 溯源方法现状

现有溯源方法可分四类：

**（1）自引用方法**——让LLM在生成时同时输出引用标记。[LongCite](https://arxiv.org/abs/2409.02897)构建了LongBench-Cite基准和LongCite-45k监督微调数据集，训练模型生成句子级引用，超过GPT-4o引用质量；[C²-Cite](https://arxiv.org/abs/2602.00004)通过上下文感知机制将引用标记从无语义占位符转为知识指针，引用质量提升5.8%；[SelfCite](https://arxiv.org/abs/2502.09604)利用上下文消融作为自监督奖励，通过偏好优化使引用F1提升5.3个点。但自引用方法在改写场景下普遍失效：[GenProve](https://arxiv.org/abs/2601.04932)揭示模型在引用型溯源上表现好，但在推理型上显著下降；[TROVE](https://arxiv.org/abs/2503.15289)定义了quotation/compression/inference三类溯源关系，测试结果显示LLM在inference类上表现最差。

**（2）后处理匹配方法**——生成后用文本匹配修正引用。[CiteFix](https://arxiv.org/abs/2504.15629)用关键词+语义匹配+LLM后处理修正引用，相对提升15.46%，但依赖表面匹配，对大幅改写无效。

**（3）基于模型内部的归因方法**——利用模型注意力或激活值判断依赖。[MIRAGE](https://arxiv.org/abs/2406.13663)用显著性方法检测上下文敏感token并配对检索文档；[ARC-JSD](https://arxiv.org/abs/2505.16415)用Jensen-Shannon散度比较遮挡前后的输出分布变化来归因，无需梯度计算，且揭示了特定注意力头和MLP层负责上下文归因；[ContextCite](https://arxiv.org/abs/2409.00729)提出简洁可扩展的上下文归因方法，应用于验证、上下文裁剪和投毒检测。

**（4）先归因后生成方法**——先选源片段再生成。[Attribute First, then Generate](https://arxiv.org/abs/2403.17104)将生成分解为内容选择、句子规划、句子生成三步，使源片段同时成为归因；[Atomic Fact Decomposition](https://arxiv.org/abs/2410.16708)将长回答分解为原子事实再逐一溯源，提出新指标$Attr_p$评估归因精度。

### 2.2 关键发现

- **自引用引用幻觉问题严重**：[VeriCite](https://arxiv.org/abs/2510.11394)指出自引用常引用不存在的来源或标注错误；[Source-Aware Training](https://arxiv.org/abs/2404.01019)显示LLM对知识来源"不知不觉"，需要特殊训练才能归因。
- **改写和推理是核心难点**：[GenProve](https://arxiv.org/abs/2601.04932)的实验表明模型在quotation归因上表现良好，但在inference归因上F1显著下降，存在"推理鸿沟"。
- **表面匹配在改写下失效**：[CiteFix](https://arxiv.org/abs/2504.15629)的修正方法依赖关键词+语义相似度，当生成内容对原文大幅改写后匹配失败。
- **NLI信号可弥补表面匹配不足**：[Document Attribution](https://arxiv.org/abs/2505.06324)验证了NLI蕴含判断可提升归因准确率；[SynQA](https://arxiv.org/abs/2504.05317)用合成数据微调小模型做上下文归因，验证了NLI信号的有效性。
- **模型内部信号可捕捉隐式依赖**：[ARC-JSD](https://arxiv.org/abs/2505.16415)的JSD方法在多个RAG基准上优于基于替代模型的方法，且无需微调或梯度计算。

### 2.3 研究空白

现有方法存在两个不足：**（1）单一归因信号覆盖不足**——自引用依赖模型训练、文本匹配依赖表面相似度、模型内部方法单独使用时对直接引用场景不如NLI互补；**（2）对改写类型的自适应能力缺失**——所有方法用固定策略处理所有归因，未针对改写/压缩/推理等不同类型动态调整。



## 三、技术方案与选型理由

### 3.1 系统架构

```
用户问题 → 检索(BM25+BGE-small双路+BGE-Reranker重排)
         → 生成回答(Qwen2.5-7B-Instruct-AWQ)
         → 原子事实分解(Prompt驱动)
         → 归因分类(NLI+Sim+JSD三信号融合+动态权重+重检索)
         → 可视化呈现(Gradio,绿/黄/红三色标注)
```

### 3.2 核心设计理由

| 设计选择       | 选项              | 选择理由                                                     |
| -------------- | ----------------- | ------------------------------------------------------------ |
| 生成与归因解耦 | vs. 端到端训练    | 解耦后归因管线可对任意生成模型工作，且不干扰生成质量         |
| 原子事实级粒度 | vs. 句子级/段落级 | [Atomic Fact Decomposition](https://arxiv.org/abs/2410.16708)证明分解后归因更精确 |
| NLI蕴含判断    | vs. 纯文本匹配    | [Document Attribution](https://arxiv.org/abs/2505.06324)验证NLI在改写下优于匹配 |
| JSD上下文归因  | vs. 注意力方法    | [ARC-JSD](https://arxiv.org/abs/2505.16415)无需梯度、无需微调，且揭示模型内部依赖路径 |
| 动态权重       | vs. 固定权重      | 不同改写类型需要不同信号组合，固定权重无法适应               |


## 四、Baseline与改进方案

### 4.1 Baseline

**B1：Self-Citation**——Qwen2.5-7B通过prompt生成内联引用标记`[1][2]`，参照[LongCite](https://arxiv.org/abs/2409.02897)的prompt格式。

**B2：LongCite-8B**——当前引用生成SOTA模型，经专门训练可生成句子级引用。作为强baseline检验端到端训练方法的局限。

### 4.2 改进方案：D&A框架（Decompose & Attribute）

**阶段1——原子事实分解**：用prompt将LLM回答拆解为不可再分的事实性陈述，参考[Atomic Fact Decomposition](https://arxiv.org/abs/2410.16708)。

**阶段2——归因与分类**：对每个原子事实$f_i$和源片段$s_j$，计算三信号融合分数：

$$\text{Score}(f_i, s_j) = \alpha \cdot \text{NLI}(s_j \Rightarrow f_i) + \beta \cdot \text{Sim}(f_i, s_j) + \gamma \cdot \text{JSD}(f_i, s_j)$$

- **NLI**（DeBERTa-v3-base）：判断源片段是否蕴含原子事实，捕捉改写场景
- **Sim**（BGE-small-zh余弦相似度）：捕捉直接引用场景
- **JSD**（遮挡前后输出分布散度，参考[ARC-JSD](https://arxiv.org/abs/2505.16415)）：捕捉模型内部隐式依赖

同时，采用**动态权重策略**：给定任意一篇检索文档和生成的回答，系统会优先计算轻量级的字面相似度（Sim）和语义蕴含（NLI）。若Sim较高，判定为直接引用，两者的权重均衡分布；若Sim低但NLI高，判定为同义改写或文本压缩，此时NLI占据绝对的主导权重；只有当这两种常规信号都极低、且尚未找到归因依据时，系统才会按需启动计算成本较高的JSD指标，去捕捉模型内部的隐式推理依赖，并让JSD接管主要权重。这种策略既避免了无效计算，又能灵活适配各种变换场景，而其中具体的判定阈值和权重比例不靠人工“拍脑袋”决定，而是统一通过在小规模验证集上搜索最优F1分数来自动调优确定。


## 五、实验设计

### 5.1 数据集

| 数据集                 | 用途               | 来源                                                         |
| ---------------------- | ------------------ | ------------------------------------------------------------ |
| LongBench-Cite         | 主实验基准         | [LongCite](https://arxiv.org/abs/2409.02897)公开             |
| 同时，拟设计改写测试集 | 改写鲁棒性专项评估 | 自行构造（用LLM对LongBench-Cite源文档做同义改写、压缩、跨文档推理三类变换，每类~70条） |

### 5.2 实验组

| 组别  | 方法                              | 目的                       |
| ----- | --------------------------------- | -------------------------- |
| B1    | Qwen2.5-7B + Self-Citation prompt | 弱baseline                 |
| B2    | LongCite-8B 直接引用              | 强baseline（SOTA引用模型） |
| M1    | D&A (NLI+Sim)                     | 双信号改进                 |
| M2    | D&A (NLI+Sim+JSD)                 | 三信号完整方案             |
| A1-A3 | M2分别去掉NLI/Sim/JSD             | 信号消融                   |
| A4    | M2固定等权                        | 动态权重消融               |

### 5.3 对比实验

**实验1——主对比（B1/B2/M1/M2）**：LongBench-Cite上溯源F1、精确率、召回率、推理延迟。

**实验2——消融实验（M2 vs A1/A2/A3/A4）**：原文+改写测试集上的F1，展示每个信号及动态权重的独立贡献。

**实验3——改写鲁棒性专项**：原文、同义改写、压缩改写、推理型四组测试集上的F1对比，核心结论预期：**B2(LongCite)在改写和推理上显著下降，M2因NLI+JSD信号下降更小。**

**实验4——粒度对比**：段落级/句子级/原子事实级的溯源F1对比。

### 5.4 核心指标

- 溯源精确率、召回率、F1（主指标）
- 可信度分类准确率（强/弱/未溯源三档）
- 改写F1相对原文的下降幅度（改写鲁棒性核心指标）
- 推理延迟（效率指标）

### 5.5 失败案例分析框架

预先定义四类预期失败模式，实验中针对性收集：
1. **多源融合失败**：一个原子事实来自多个源片段综合，系统只找到一个
2. **推理跳跃失败**：需多步推理的归因，NLI无法识别
3. **歧义消解失败**：多个源片段表面相似但语义不同
4. **模型参数知识干扰**：输出不在检索文档中的内容，三信号都低

## 六、深入分析：改写与摘要内容的溯源鲁棒性

### 6.1 研究现状

细粒度溯源是LLM可信性研究的核心议题。[LongCite](https://arxiv.org/abs/2409.02897)首次实现句子级引用生成但未针对改写场景优化；[SelfCite](https://arxiv.org/abs/2502.09604)用自监督消融奖励提升引用但依赖模型自身判断；[CiteFix](https://arxiv.org/abs/2504.15629)用后处理修正引用但依赖表面匹配；[ARC-JSD](https://arxiv.org/abs/2505.16415)从模型内部行为归因但未与语义信号结合；[GenProve](https://arxiv.org/abs/2601.04932)首次区分quotation/compression/inference并揭示了推理型溯源的性能鸿沟；[TROVE](https://arxiv.org/abs/2503.15289)系统定义了细粒度溯源关系分类但仅做基准测试；[VeriCite](https://arxiv.org/abs/2510.11394)提出三阶段验证框架但未针对改写设计自适应机制。

### 6.2 现有方法不足

在改写场景下，现有方法存在三个核心不足：

1. **自引用方法训练偏差**：[LongCite](https://arxiv.org/abs/2409.02897)的训练数据中改写配对远少于直接引用配对，导致模型对改写内容的引用准确率偏低；[GenProve](https://arxiv.org/abs/2601.04932)证实模型在推理型溯源上的F1显著低于引用型。
2. **后处理方法表面依赖**：[CiteFix](https://arxiv.org/abs/2504.15629)依赖关键词+语义相似度匹配，大幅改写后表面特征消失导致匹配失败。
3. **单一信号覆盖不全**：自引用依赖模型训练质量、文本匹配依赖表面相似度、模型内部方法（如[ARC-JSD](https://arxiv.org/abs/2505.16415)）对直接引用场景不如NLI互补。

### 6.3 本课题思路

提出NLI+Sim+JSD三信号融合的D&A框架，通过动态权重策略针对不同改写类型自适应调整信号组合：改写场景提升NLI权重、隐式依赖场景提升JSD权重、直接引用场景均衡分配。这一设计直接针对上述三个不足——NLI捕捉语义蕴含替代表面匹配，JSD从模型内部行为揭示隐式依赖，三信号互补覆盖不同场景。

### 6.4 局限性

- JSD在推理型归因上仍受限于模型自身的生成偏好，若模型从未依赖某片段，JSD无法检测
- NLI模型对跨文档推理蕴含的判断能力有限
- 延迟激活JSD策略可能遗漏部分边缘case


## 七、后续开展计划




| 阶段 | 时间 | 核心内容 | 关键交付物 |
| :--- | :--- | :--- | :--- |
| **前期筹备与基线** | Day 1-10 | 完成环境搭建与量化模型部署；准备LongBench-Cite数据并构造改写测试集；跑通自引用与LongCite的Baseline及评估流程。 | Baseline实验结果与评估管线 |
| **核心算法研发** | Day 11-20 | 实现回答的原子事实分解模块；开发融合NLI、Sim与JSD三信号的动态权重归因算法，并完成可信度分类逻辑。 | 分解与归因模块代码 |
| **实验与总结交付** | Day 21-30 | 运行对比/消融实验并进行Badcase分析；打磨Gradio可视化交互Demo；整理所有代码并完成结题报告撰写。 | 实验数据、Demo与结题报告 |

*声明：以上为初步框架，实际执行顺序与具体排期可能与计划不完全相同。*

## 八、参考文献

1. Zhang, J., Bai, Y., et al. "LongCite: Enabling LLMs to Generate Fine-grained Citations in Long-context QA." arXiv:2409.02897, 2024. https://arxiv.org/abs/2409.02897
2. Huang, X., et al. "SelfCite: Self-Supervised Alignment for Context Attribution in Large Language Models." arXiv:2502.09604, 2025. https://arxiv.org/abs/2502.09604
3. Wang, Z., et al. "GenProve: Learning to Generate Text with Fine-Grained Provenance." arXiv:2601.04932, 2026. https://arxiv.org/abs/2601.04932
4. Yang, Z., et al. "TROVE: A Challenge for Fine-Grained Text Provenance via Source Sentence Tracing and Relationship Classification." arXiv:2503.15289, 2025. https://arxiv.org/abs/2503.15289
5. Amplayo, L., et al. "CiteFix: Enhancing RAG Accuracy Through Post-Processing Citation Correction." arXiv:2504.15629, 2025. https://arxiv.org/abs/2504.15629
6. Zhao, H., et al. "Attributing Response to Context: A Jensen-Shannon Divergence Driven Mechanistic Study of Context Attribution in Retrieval-Augmented Generation." arXiv:2505.16415, 2025. https://arxiv.org/abs/2505.16415
7. Wu, Z., et al. "VeriCite: Towards Reliable Citations in Retrieval-Augmented Generation via Rigorous Verification." arXiv:2510.11394, 2025. https://arxiv.org/abs/2510.11394
8. Wu, T., et al. "C²-Cite: Contextual-Aware Citation Generation for Attributed Large Language Models." arXiv:2602.00004, 2025. https://arxiv.org/abs/2602.00004
9. Shang, S., et al. "MIRAGE: Model Internals-based Answer Attribution for Trustworthy Retrieval-Augmented Generation." arXiv:2406.13663, 2024. https://arxiv.org/abs/2406.13663
10. Li, S., et al. "Source-Aware Training Enables Knowledge Attribution in Language Models." arXiv:2404.01019, 2024. https://arxiv.org/abs/2404.01019
11. Qin, Y., et al. "Attribute First, then Generate: Locally-attributable Grounded Text Generation." arXiv:2403.17104, 2024. https://arxiv.org/abs/2403.17104
12. Li, J., et al. "Atomic Fact Decomposition Helps Attributed Question Answering." arXiv:2410.16708, 2024. https://arxiv.org/abs/2410.16708
13. Raulamo, N., et al. "On Synthesizing Data for Context Attribution in Question Answering." arXiv:2504.05317, 2025. https://arxiv.org/abs/2504.05317
14. Lango, M., et al. "Document Attribution: Examining Citation Relationships using Large Language Models." arXiv:2505.06324, 2025. https://arxiv.org/abs/2505.06324
15. Yang, Z., et al. "HoT: Highlighted Chain of Thought for Referencing Supporting Facts from Inputs." arXiv:2503.02003, 2025. https://arxiv.org/abs/2503.02003
16. Kazemi, M., et al. "Scalable Influence and Fact Tracing for Large Language Model Pretraining." arXiv:2410.17413, 2024. https://arxiv.org/abs/2410.17413
17. Li, D., et al. "DebugLM: Learning Traceable Training Data Provenance for LLMs." arXiv:2603.17884, 2026. https://arxiv.org/abs/2603.17884
18. Petroni, A., et al. "Probing for Knowledge Attribution in Large Language Models." arXiv:2602.22787, 2026. https://arxiv.org/abs/2602.22787
19. Li, Z., et al. "NanoKnow: How to Know What Your Language Model Knows." arXiv:2602.20122, 2026. https://arxiv.org/abs/2602.20122
20. Gadiraju, N., et al. "Tracing the Data Trail: A Survey of Data Provenance, Transparency and Traceability in LLMs." arXiv:2601.14311, 2026. https://arxiv.org/abs/2601.14311
21. Liu, J., et al. "A Survey of Large Language Models Attribution." arXiv:2311.03731, 2023. https://arxiv.org/abs/2311.03731
22. Fan, C., et al. "TracLLM: A Generic Framework for Attributing Long Context LLMs." arXiv:2506.04202, 2025. https://arxiv.org/abs/2506.04202
23. Meng, K., et al. "Knowledge Circuits in Pretrained Transformers." arXiv:2405.17969, 2024. https://arxiv.org/abs/2405.17969
24. Geva, N., et al. "On Relation-Specific Neurons in Large Language Models." arXiv:2502.17355, 2025. https://arxiv.org/abs/2502.17355
25. Zhao, X., et al. "Cite Pretrain: Retrieval-Free Knowledge Attribution for Large Language Models." arXiv:2506.17585, 2025. https://arxiv.org/abs/2506.17585
26. Kobayashi, S., et al. "Tracing the Roots of Facts in Multilingual Language Models." arXiv:2403.05189, 2024. https://arxiv.org/abs/2403.05189
27. Xie, T., et al. "Probing Language Models on Their Knowledge Source." arXiv:2410.05817, 2024. https://arxiv.org/abs/2410.05817
28. Elazar, Y., et al. "Towards Tracing Factual Knowledge in Language Models Back to the Training Data." arXiv:2205.11482, 2022. https://arxiv.org/abs/2205.11482
29. Cohen, R., et al. "ContextCite: Attributing Model Generation to Context." arXiv:2409.00729, 2024. https://arxiv.org/abs/2409.00729