# 云雾 (yunwu.ai) 计费分析与预算规划

## 计费公式

```
费用(USD) = (prompt_tokens × 模型倍率 + completion_tokens × 补全倍率) × 分组倍率 ÷ 50000
```

- 所有模型分组倍率 = **1.5×**（云雾代理加价）
- 验证：gpt-4o，45 in + 3 out → (45×1.25 + 3×4.0) × 1.5 / 50000 = `$0.002047`
- ⚠️ 云雾官网「验证示例」写的 `$0.000214` 算错一位，正确是 `$0.002047`

## 实际付费单价（×1.5 分组后，USD/1K tokens）

| 模型 | prompt | completion | completion / prompt 比 |
|---|---:|---:|---:|
| gpt-4o | 0.0375 | 0.120 | 3.2× |
| deepseek-v3 | 0.030 | 0.120 | 4× |
| qwen2.5-72b-instruct | 0.060 | 0.090 | 1.5× |
| **gpt-4o-mini** | **0.0021** | 0.120 | **57×** |
| **deepseek-chat** | 0.030 | **0.045** | 1.5× |
| **qwen2.5-7b-instruct** | 0.0075 | 0.060 | 8× |

## 反直觉点

1. **OpenAI 官方 gpt-4o-mini completion = $0.0006/1K，云雾这里 $0.120/1K —— 贵 200×**。云雾的 mini 只在「长输入 + 极短输出」（典型场景：NLI judge）时才真的便宜。
2. **deepseek-chat 是这家完成倍率最低的（1.5×）**，对话型任务（3:1 输出比）的最佳省档选择。
3. **qwen2.5-72b 在 RAG 长上下文下最坑**：2000 in × $0.060/1K = $0.12/条；100 条评估光生成 ~¥85。

## 三套组合（100 条 LongCite-45k 样本）

假设单条：生成 2000 in + 300 out / 分解 200 in + 150 out / 5 atoms × 5 chunks NLI（80 in + 4 out 每次）；¥7 = $1。

| 阶段 | 强档 | 中档 | **省档（采用）** |
|---|---:|---:|---:|
| 生成 (n=100) | qwen2.5-72b ¥103 | qwen2.5-72b ¥103 | qwen2.5-7b **¥23** |
| 分解 (n=100) | deepseek-v3 ¥17 | deepseek-chat ¥9 | deepseek-chat **¥9** |
| NLI judge (n=2500) | gpt-4o ¥61 | gpt-4o-mini ¥11 | gpt-4o-mini **¥11** |
| 小计 | ¥181 | ¥123 | **¥43** |
| 改写测试集 (一次性，deepseek-v3) | ¥75 | ¥75 | **¥75** |
| **总计 / ¥200** | ¥256 ❌ | ¥198 ⚠️ | **¥118 ✅** |

## 当前默认（写入 `.env.local`）

```bash
PARAPHRASE_MODEL="deepseek-v3"           # 改写测试集，一次性，质量优先
DECOMPOSE_MODEL="deepseek-chat"          # 完成倍率 1.5× 最低
JUDGE_MODEL="gpt-4o-mini"                # NLI 80:1 比例，mini 大优势
QWEN_API_MODEL="qwen2.5-7b-instruct"     # 生成，调用次数大头
```

## 预算余量怎么用（剩 ¥80）

- 改写测试集迭代 200 条新增（~¥75）
- 消融实验：把生成切到 72b 跑同 50 条对比（~¥50）
- Badcase 复跑

## 何时升级

跑完 5 条 dry-run 后看实测 token 消耗，如果：
- 平均 NLI 调用 < 1500 次/100 条 → 把 JUDGE 升到 gpt-4o（多花 ~¥30）
- 改写测试集质量 < 预期 → 升到 claude-sonnet-4-5（贵约 2-3×）
- 主表汇报需要更强生成 → 跑一组 72b 消融（额外 ~¥80）

---

## 实测 Calibration（2026-05-05 dry-run）

### Run 1: paraphrase mock × 5 条（生成器被短路）

```
deepseek-chat       n=5    330 prompt /  115 comp   $0.0151   ¥0.106
gpt-4o-mini         n=12   828 prompt /   35 comp   $0.0059   ¥0.042
TOTAL               n=17  1158 prompt /  150 comp   $0.0210   ¥0.147
```

⚠️ qwen 生成器 0 次调用 — `Pipeline.run()` 里 `answer = sample.answer or generate(...)`，
mock 改写测试集每条 `answer` 字段已填，被 `or` 短路。所以这次只测出 decompose+judge。

### Run 2: LongCite-45k 第一条（清空 answer，36 chunk 全塞，无 retriever）

```
deepseek-chat            n=1     98 prompt /   40 comp   $0.0047   ¥0.033   decompose
gpt-4o-mini              n=15  1443 prompt /   40 comp   $0.0078   ¥0.055   NLI judge
qwen2.5-7b-instruct      n=1    344 prompt /   62 comp   $0.0063   ¥0.044   生成
TOTAL                    n=17  1885 prompt /  142 comp   $0.0189   ¥0.132
```

predicted_citations 正常产出（3 atoms × 3-5 chunks）。

### 与原估算对比（100 条线性外推）

| 阶段 | 原估算 | Run 2 实测 ×100 | 差距原因 |
|---|---:|---:|---|
| 生成 | ¥23 | ¥4.4 | 原假设 2000 in + 300 out，实测 344 + 62（LongCite 文档比想象短，单 chunk ~10 token）|
| 分解 | ¥9 | ¥3.3 | 原假设 200 in + 150 out，实测 98 + 40 |
| NLI judge | ¥11 | ¥5.5 | 原假设 5 atoms × 5 chunks = 25 次，实测 3×5=15 次 |
| **小计** | ¥43 | **¥13.2** | 全程实测低 3-4× |

### 三件读出来的事

1. **生成器只占 23% 开销** — NLI judge（41%）是大头。chunk 数（=judge 调用 = atoms × top-k）
   是预算的真正变量；原估算高估了生成、低估了 judge 占比。
2. **原 ¥118 economy combo 远比预期宽裕**，剩余 ¥87 余量足够：
   - 跑 200 条全量 LongCite 评估（~¥26）
   - 升级 decompose 到 deepseek-v3（贵 1.5×，全量 ~¥5）
   - 跑 72b 消融对比（~¥80）
3. **接 retriever 后会更便宜** — 现在 36 chunk 全塞 = judge 调用上界；
   真 RAG top-k=5 时 judge 调用大约减半。

### 调整建议（仍写在 `.env.local`）

保持当前选型不变；先把改写测试集（70×3=210 条 `LLMParaphraser`，~¥75 一次性）跑出来，
再决定是否升 decompose / 加 72b 消融。预算判定从「紧」改为「宽裕」。
