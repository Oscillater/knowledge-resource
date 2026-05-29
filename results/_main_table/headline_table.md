# Main results table (auto-generated)

> F1 = citation F1 from the dataset's primary scorer (MiniCheck for LBC/ASQA, TROVE-official for TROVE, set-PRF for fixtures).

| Method | asqa | lbc_chat | trove | wice |
|---|---|---|---|---|
| b7_vericite_asqa200 | 0.7007 | — | — | — |
| block_dna_w10_tuned | — | — | — | 0.0888 |
| bm25_tuned | — | — | — | 0.6444 |
| dna_tuned | — | — | — | 0.4488 |
| exp02_lc8b.minicheck | — | 0.2508 | — | — |
| exp04_bm25.minicheck | — | 0.1593 | — | — |
| exp05_bge.minicheck | — | 0.0797 | — | — |
| exp07_dna_sent_qwen.minicheck | — | 0.1227 | — | — |
| exp08_dna_continuous_qwen.minicheck | — | 0.0655 | — | — |
| exp09_block_dna_qwen.minicheck | — | 0.1995 | — | — |
| exp15_bm25_trove50.trove_official | — | — | 0.3551 | — |
| exp16_bge_trove50.trove_official | — | — | 0.3035 | — |
| exp18_dna_sent_trove50.trove_official | — | — | 0.2669 | — |
| exp20_block_dna_trove50.trove_official | — | — | 0.0552 | — |
| exp_T0_trove_ra_gpt4o.trove_official | — | — | 0.4446 | — |
| exp_block_dna_asqa200 | 0.3337 | — | — | — |
| exp_bm25_asqa200 | 0.3500 | — | — | — |
| exp_listwise_asqa200 | 0.2034 | — | — | — |
| exp_listwise_trove.trove_official | — | — | 0.3145 | — |
| exp_silver_v2_nofloor.minicheck | — | 0.1633 | — | — |

## Per-cell details

### asqa

| Method | F1 | scorer | n / extras |
|---|---|---|---|
| b7_vericite_asqa200 | 0.7007 | ? | method=VeriCite (vendor reproduction) |
| exp_block_dna_asqa200 | 0.3337 | ? | — |
| exp_bm25_asqa200 | 0.3500 | ? | — |
| exp_listwise_asqa200 | 0.2034 | ? | — |

### lbc_chat

| Method | F1 | scorer | n / extras |
|---|---|---|---|
| exp02_lc8b.minicheck | 0.2508 | minicheck | scorer=minicheck; n_total=50 |
| exp04_bm25.minicheck | 0.1593 | minicheck | scorer=minicheck; n_total=50 |
| exp05_bge.minicheck | 0.0797 | minicheck | scorer=minicheck; n_total=50 |
| exp07_dna_sent_qwen.minicheck | 0.1227 | minicheck | scorer=minicheck; n_total=50; judge_model=lytang/MiniCheck-Flan-T5-Large; per_dataset_n=longbench-chat=50 |
| exp08_dna_continuous_qwen.minicheck | 0.0655 | minicheck | scorer=minicheck; n_total=50 |
| exp09_block_dna_qwen.minicheck | 0.1995 | minicheck | scorer=minicheck; n_total=49; judge_model=lytang/MiniCheck-Flan-T5-Large; per_dataset_n=longbench-chat=49 |
| exp_silver_v2_nofloor.minicheck | 0.1633 | minicheck | scorer=minicheck; n_total=49; judge_model=lytang/MiniCheck-Flan-T5-Large; per_dataset_n=longbench-chat=49 |

### trove

| Method | F1 | scorer | n / extras |
|---|---|---|---|
| exp15_bm25_trove50.trove_official | 0.3551 | trove_official | scorer=trove_official |
| exp16_bge_trove50.trove_official | 0.3035 | trove_official | scorer=trove_official |
| exp18_dna_sent_trove50.trove_official | 0.2669 | trove_official | scorer=trove_official |
| exp20_block_dna_trove50.trove_official | 0.0552 | trove_official | scorer=trove_official |
| exp_T0_trove_ra_gpt4o.trove_official | 0.4446 | trove_official | scorer=trove_official |
| exp_listwise_trove.trove_official | 0.3145 | trove_official | scorer=trove_official |

### wice

| Method | F1 | scorer | n / extras |
|---|---|---|---|
| block_dna_w10_tuned | 0.0888 | ? | method=D&A NoJSD (fusion τ-tuned) |
| bm25_tuned | 0.6444 | ? | method=BM25 (τ-tuned); split=subclaim |
| dna_tuned | 0.4488 | ? | method=D&A NoJSD (fusion τ-tuned) |

