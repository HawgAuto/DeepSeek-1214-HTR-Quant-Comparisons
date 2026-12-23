# DeepSeek-V4.1-Flash-1214 — HTR Quant Comparisons

Two complementary benchmarks comparing **HTR-W1.1** quantizations (`1.55`, `1.65`, `3.125`) against the broader **DeepSeek-V4.1-Flash-1214** community ecosystem (**EXLR8**, **EXL3 / SAGE-REXL3**, and **GGUF**):

1. **QuantMark 46-Model Comparison** — 42 public [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark) receipts + 3 HTR-W1.1 builds + 1 Ciru CVQ v2.3† ([`rcs.ciru.ai/quantmark`](https://rcs.ciru.ai/quantmark)) on the 70-row public teacher pack (`71,874` scored tokens, **all 46 models exact full-vocab `fp64` KL**).
2. **KLD4 6-Domain Full-Vocab Benchmark (HTR vs EXL3)** — exact full-vocab `fp64` KL divergence against cached official FP8/FP4 teacher hidden states (`182,043` overlap-free tokens) vs `SAGE 1.55`, `Mia 1.55`, and `tekosML 1.60`.

![DeepSeek-V4.1-Flash-1214 Full-Range Fidelity Map](charts/00_full_range_fidelity_map.png)

### Key Takeaways

- **HTR 1.55v1 (`1.552 bpw`)** cuts 6-domain overlap-free KL by **-27.5% vs SAGE**, **-35.5% vs Mia**, and **-44.3% vs tekosML** (`0.2055` vs `0.2836` / `0.3186` / `0.3690`).
- **Beats all three EXL3 releases on every single one of the 6 domains** across both Mean KL and Top-1 teacher agreement.
- **Stronger even with compressed Engram:** all three HTR builds were evaluated with **4-bit `lm4` Engram (~103 GiB)**, whereas all community EXL3 builds use full 8-bit FP8 Engram (~189 GiB).
- **Reference Hessians published:** dense (`41` files incl. `head.safetensors`) + surviving MoE (`24` files across layers `12, 19, 24, 38`).

---

## Part 1: QuantMark 46-Model Comparison (HTR vs Ciru CVQ, EXLR8, EXL3 & GGUF)

Evaluated on the [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark) public **DS41 `fast_core`** pack (`70` rows, `71,874` scored tokens, `V = 129,280`).

> **Merged Upstream in QuantMark (`2026-12-23`):** HTR format support ([`kindlingai/quantmark#18`](https://github.com/kindlingai/quantmark/pull/18)) and all three HTR-W1.1 submissions ([`kindlingai/quantmark#22`](https://github.com/kindlingai/quantmark/pull/22) — [`submissions/ds41/hstolte/`](https://github.com/kindlingai/quantmark/tree/main/submissions/ds41/hstolte)) are merged upstream and match the numbers here identically.
>
> **Methodological Note (Exact Full-Vocab `fp64` KL Across All 46 Models):**
> - All three **HTR-W1.1** builds (`1.55`, `1.65`, `3.125`) were evaluated on RunPod `1x A100-SXM4-80GB` (`tbspkvfnjumu2z`, `2026-12-23`) directly against the official 476 GB `deepseek-ai/DeepSeek-V4.1-Flash-1214` teacher using **exact full-vocabulary `fp64` KL divergence** (`V = 129,280`).
> - **Teacher Parity Gate vs QuantMark public pack:** **`94.85%`** Top-1 agreement (`mean |Δtop-1 logprob| = 0.0578`).
> - Both **Top-1 Teacher Match Rate** and **Mean KL** are exact full-vocabulary apples-to-apples comparisons across all 46 models (no lower-bound `*` estimates remain).

### Key QuantMark Takeaways

- **HTR-W1.1 3.125 (`307.6 GiB`)**: **`92.05%`** exact Top-1 (**#11 / 45 overall**), **`0.0390`** exact KL, **`#9 / 45`** on `DISK×KL` (`11.99`), **`#10 / 45`** on `BPW×KL` (`0.1218`), `dNLL = +0.0041`, `PPL = 5.1980` (vs teacher `5.1767`).
- **HTR-W1.1 1.65 (`213.9 GiB`)**: **`81.88%`** exact Top-1 (**#37 / 45 overall**, **#1 among all 8 models `≤ 1.75` routed bpw**), **`0.2160`** exact KL (`dNLL = +0.1170`, `PPL = 5.8190`) — beats `SAGE REXL3 1.55` (`298.3 GiB`, `81.74%` Top-1, `0.2225` KL) while being **`84.4 GiB` smaller on disk**.
- **HTR-W1.1 1.55 (`208.0 GiB`)**: **`81.20%`** exact Top-1 (**#40 / 45 overall**), **`0.2365`** exact KL (`dNLL = +0.1278`, `PPL = 5.8823`) — the **smallest total disk footprint on the entire 45-model board**, beating `kaitchup dondon IQ1_S` (`215.9 GiB`, `0.2686` KL) and `Mia EXL3 1.55` (`297.3 GiB`, `0.2879` KL).

### QuantMark Visual Comparisons

#### 1. Full 46-Model Leaderboard (Exact Top-1 Match Rate)
![QuantMark Full 46-Model Leaderboard](charts/05_quantmark_full_leaderboard_top1.png)

#### 1b. Full 46-Model Fidelity × Size Efficiency Leaderboard (`Fidelity % / GiB`)
![QuantMark Full 46-Model Fidelity x Size Leaderboard](charts/05c_quantmark_full_leaderboard_fidelity_x_size.png)

#### 2. Storage Efficiency Frontier (Total Disk Footprint vs Top-1)
![QuantMark Disk Footprint Pareto Frontier](charts/06_quantmark_disk_size_pareto.png)

#### 3. Routed MoE bpw Frontier (with ≤ 1.75 bpw Zoom Inset)
![QuantMark Routed bpw Frontier](charts/07_quantmark_routed_bpw_frontier.png)

#### 4. Per-Domain KL Heatmap (10 Domains, Tier-Matched Neighbors)
![QuantMark Per-Domain Comparison Heatmap](charts/08_quantmark_per_domain_comparison.png)

#### 5. Size vs KL Divergence Pareto Frontier (`DISK_GiB` vs `KL`)
![QuantMark Disk Size vs KL Pareto Frontier](charts/09_quantmark_disk_vs_kl_pareto.png)

#### 6. Size × KL Efficiency Ranking (All 46 Models)
![QuantMark Size x KL Efficiency Ranking](charts/10_quantmark_size_x_kl_ranking.png)

### QuantMark Fidelity × Size Table (Higher `Fidelity % / GiB` is Better — All 46 Models)

Official QuantMark formula: **`Fidelity % = 100 × exp(−macro_all_kl)`**, where `macro_all_kl` is the unweighted mean across the 10 domains (`build_leaderboard.py`).
Tier bands: **S** (≥97%, Near-Lossless) · **A** (95–97%, High Fidelity) · **B** (92–95%, Balanced) · **C** (88–92%, Compact) · **D** (<88%, Extreme).

> **† Ciru CVQ v2.3 note:** Scored from [`rcs.ciru.ai/quantmark`](https://rcs.ciru.ai/quantmark) (`QuantMark-1214-results.json`, exact full-vocab `fp64` vs **Native FP8+MXFP4 on Ciru RCS / M5 Ultra**, 71,874 tokens). Its `disk_size_gib` = **369.350 GiB** (180.224 GiB CVQ decoder + 189.127 GiB native Engram). Vs the QuantMark PyTorch teacher pack (top-20 API bound): CVQ macro KL ≥ `0.046433` (Fidelity ≤ `95.46%`, Top-1 `89.94%`); Native RCS macro KL ≥ `0.011301` (Fidelity ≤ `98.88%`, Top-1 `95.29%`).

![QuantMark Fidelity x Size](charts/12_quantmark_fidelity_x_size.png)

| # | Model | Format | Routed bpw | Disk (GiB) | Macro KL (10d) | Tok-Wt KL | Top-1 % | QuantMark Fidelity % | Tier | Fidelity % / GiB |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 1 | Xylolabs 256GB | GGUF | 2.206 | 208.3 | 0.14466 | 0.15688 | 84.71% | 86.53% | D | 0.4155 |
| 2 | **HTR-W1.1 1.55 (lm4 Engram) *** | HTR | 1.552 | 208.0 | 0.20439 | 0.23650 | 81.20% | **81.51%** | D | **0.3919** |
| 3 | **HTR-W1.1 1.65 (lm4 Engram) *** | HTR | 1.645 | 213.9 | 0.18558 | 0.21598 | 81.88% | **83.06%** | D | **0.3883** |
| 4 | Unsloth UD-IQ1_S | GGUF | 1.696 | 217.0 | 0.20872 | 0.22760 | 81.50% | 81.16% | D | 0.3741 |
| 5 | Unsloth UD-IQ1_M | GGUF | 1.946 | 233.2 | 0.14737 | 0.15791 | 84.41% | 86.30% | D | 0.3700 |
| 6 | magnitudedev IQ2_XXS | GGUF | 1.938 | 231.7 | 0.15902 | 0.17311 | 84.00% | 85.30% | D | 0.3681 |
| 7 | kaitchup dondon IQ1_S | GGUF | 1.650 | 215.9 | 0.25112 | 0.26856 | 80.23% | 77.79% | D | 0.3604 |
| 8 | AtomicChat GSQ-RCO IQ1_M | GGUF | 1.686 | 215.6 | 0.26189 | 0.28062 | 79.41% | 76.96% | D | 0.3570 |
| 9 | AtomicChat GSQ-RCO IQ2_XXS | GGUF | 1.944 | 231.9 | 0.19473 | 0.21208 | 82.04% | 82.31% | D | 0.3549 |
| 10 | AtomicChat AD-IQ1_M | GGUF | 2.087 | 243.5 | 0.18480 | 0.20041 | 82.77% | 83.13% | D | 0.3413 |
| 11 | AtomicChat GSQ-RCO IQ2_XS | GGUF | 2.579 | 272.1 | 0.10349 | 0.11003 | 86.90% | 90.17% | C | 0.3314 |
| 12 | Unsloth UD-IQ2_XXS | GGUF | 2.309 | 279.8 | 0.09955 | 0.10572 | 87.08% | 90.52% | C | 0.3235 |
| 13 | AtomicChat AD-IQ2_XS | GGUF | 2.763 | 286.2 | 0.08597 | 0.09132 | 88.15% | 91.76% | C | 0.3206 |
| 14 | AtomicChat GSQ-RCO Q2_K-Fast | GGUF | 2.749 | 282.8 | 0.09882 | 0.10629 | 86.88% | 90.59% | C | 0.3203 |
| 15 | **HTR-W1.1 3.125 (lm4 Engram) *** | HTR | 3.125 | 307.6 | 0.03598 | 0.03898 | 92.05% | **96.47%** | A | **0.3136** |
| 16 | magnitudedev IQ3_XXS | GGUF | 3.062 | 303.5 | 0.05856 | 0.06212 | 90.21% | 94.31% | B | 0.3108 |
| 17 | AtomicChat AD-Q2_K | GGUF | 3.031 | 303.3 | 0.07456 | 0.07974 | 88.86% | 92.82% | B | 0.3061 |
| 18 | Project Maya-S | GGUF | 2.062 | 289.3 | 0.13516 | 0.14590 | 84.74% | 87.36% | D | 0.3020 |
| 19 | Unsloth UD-Q2_K_XL | GGUF | 2.813 | 311.8 | 0.06431 | 0.06774 | 89.63% | 93.77% | B | 0.3007 |
| 20 | Project Maya-XS | GGUF | 1.613 | 259.0 | 0.25122 | 0.27404 | 79.44% | 77.79% | D | 0.3003 |
| 21 | Project Maya-M | GGUF | 2.396 | 310.4 | 0.09489 | 0.10229 | 87.35% | 90.95% | C | 0.2930 |
| 22 | DeepSeek-V4.1-Flash EXLR8 (k2) | EXLR8 | 2.000 | 324.9 | 0.08983 | 0.09817 | 87.37% | 91.41% | C | 0.2814 |
| 23 | AtomicChat AD-Q3_K | GGUF | 3.763 | 349.5 | 0.03272 | 0.03471 | 92.78% | 96.78% | A | 0.2769 |
| 24 | OpenferenceLabs Q3_K_M | GGUF | 3.808 | 323.6 | 0.11809 | 0.12499 | 85.88% | 88.86% | C | 0.2746 |
| 25 | SAGE REXL3 1.55bpw (1x Spark) | EXL3 | 1.544 | 298.3 | 0.21205 | 0.22246 | 81.74% | 80.89% | D | 0.2712 |
| 26 | DeepSeek-V4.1-Flash EXLR8 (k2p5) | EXLR8 | 2.500 | 356.5 | 0.05280 | 0.05690 | 90.62% | 94.86% | B | 0.2661 |
| 27 | DeepSeek-V4.1-Flash EXLR8 (2.55 bpw) | EXLR8 | 2.546 | 359.4 | 0.05097 | 0.05632 | 90.34% | 95.03% | A | 0.2644 |
| 28 | mxxm-t MXFP4 | GGUF | 4.250 | 375.8 | 0.02118 | 0.02277 | 94.35% | 97.90% | S | 0.2605 |
| 29 | Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw) | EXL3 | 2.500 | 360.1 | 0.06834 | 0.07378 | 89.21% | 93.39% | B | 0.2593 |
| 30 | Mia-AiLab EXL3 One-DGX-Spark (1.55bpw) | EXL3 | 1.550 | 297.3 | 0.26721 | 0.28794 | 79.16% | 76.55% | D | 0.2575 |
| 31 | **Ciru CVQ v2.3 (2.58 bpw MoE, W8 head) †** | CVQ | 2.580 | 369.4 | 0.05872 | 0.06203 | 90.33% | **94.30%** | B | **0.2553** |
| 32 | DeepSeek-V4.1-Flash EXLR8 (2.85 bpw) | EXLR8 | 2.846 | 378.4 | 0.04046 | 0.04408 | 91.54% | 96.03% | A | 0.2538 |
| 33 | DeepSeek-V4.1-Flash EXLR8 (2.93 bpw) | EXLR8 | 2.925 | 383.4 | 0.03868 | 0.04169 | 91.88% | 96.21% | A | 0.2509 |
| 34 | micachi EXL3 2.8bpw | EXL3 | 2.772 | 378.6 | 0.05152 | 0.05650 | 90.51% | 94.98% | B | 0.2509 |
| 35 | SAGE REXL3 2.84bpw (2x Spark) | EXL3 | 2.840 | 383.1 | 0.04459 | 0.04701 | 91.46% | 95.64% | A | 0.2497 |
| 36 | DeepSeek-V4.1-Flash EXLR8 (k3) | EXLR8 | 3.000 | 388.2 | 0.03638 | 0.03864 | 92.31% | 96.43% | A | 0.2484 |
| 37 | Unsloth UD-IQ3_S | GGUF | 3.729 | 394.5 | 0.02854 | 0.02964 | 93.14% | 97.19% | S | 0.2463 |
| 38 | Mia-AiLab EXL3 v3 (2.92bpw) | EXL3 | 2.900 | 387.1 | 0.04826 | 0.05156 | 90.92% | 95.29% | A | 0.2462 |
| 39 | Xylolabs MXFP4_MOE | GGUF | 4.250 | 403.2 | 0.01988 | 0.02039 | 94.63% | 98.03% | S | 0.2431 |
| 40 | AtomicChat AD-MXFP4 | GGUF | 4.250 | 403.3 | 0.01976 | 0.02027 | 94.63% | 98.04% | S | 0.2431 |
| 41 | OpenferenceLabs Q2_K | GGUF | 2.896 | 246.5 | 0.52850 | 0.56705 | 70.76% | 58.95% | D | 0.2391 |
| 42 | OpenferenceLabs Q4_K_M | GGUF | 4.844 | 414.3 | 0.04163 | 0.04447 | 91.64% | 95.92% | A | 0.2315 |
| 43 | DeepSeek-V4.1-Flash EXLR8 (k4) | EXLR8 | 4.000 | 451.4 | 0.02340 | 0.02448 | 93.85% | 97.69% | S | 0.2164 |
| 44 | Unsloth UD-Q3_K_XL | GGUF | 3.997 | 457.5 | 0.02401 | 0.02462 | 93.75% | 97.63% | S | 0.2134 |
| 45 | Unsloth UD-Q4_K_XL | GGUF | 4.250 | 472.0 | 0.01872 | 0.01920 | 94.63% | 98.15% | S | 0.2079 |
| 46 | mxxm-t MXFP4-E8 | GGUF | 4.250 | 473.1 | 0.01917 | 0.01977 | 94.63% | 98.10% | S | 0.2074 |

### Size × KL Efficiency Tables (Lower is Better — All 46 Exact Full-Vocab `fp64`)

| # | Model | Format | Routed bpw | Disk (GiB) | Tok-Wt KL | Macro KL | DISK × KL | Top-1 % | Fidelity % |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | AtomicChat AD-MXFP4 | GGUF | 4.250 | 403.3 | 0.02027 | 0.01976 | 8.18 | 94.63% | 98.04% |
| 2 | Xylolabs MXFP4_MOE | GGUF | 4.250 | 403.2 | 0.02039 | 0.01988 | 8.22 | 94.63% | 98.03% |
| 3 | mxxm-t MXFP4 | GGUF | 4.250 | 375.8 | 0.02277 | 0.02118 | 8.56 | 94.35% | 97.90% |
| 4 | Unsloth UD-Q4_K_XL | GGUF | 4.250 | 472.0 | 0.01920 | 0.01872 | 9.06 | 94.63% | 98.15% |
| 5 | mxxm-t MXFP4-E8 | GGUF | 4.250 | 473.1 | 0.01977 | 0.01917 | 9.35 | 94.63% | 98.10% |
| 6 | DeepSeek-V4.1-Flash EXLR8 (k4) | EXLR8 | 4.000 | 451.4 | 0.02448 | 0.02340 | 11.05 | 93.85% | 97.69% |
| 7 | Unsloth UD-Q3_K_XL | GGUF | 3.997 | 457.5 | 0.02462 | 0.02401 | 11.26 | 93.75% | 97.63% |
| 8 | Unsloth UD-IQ3_S | GGUF | 3.729 | 394.5 | 0.02964 | 0.02854 | 11.70 | 93.14% | 97.19% |
| 9 | **HTR-W1.1 3.125 (lm4 Engram) *** | HTR | 3.125 | 307.6 | 0.03898 | 0.03598 | **11.99** | 92.05% | 96.47% |
| 10 | AtomicChat AD-Q3_K | GGUF | 3.763 | 349.5 | 0.03471 | 0.03272 | 12.13 | 92.78% | 96.78% |
| 11 | DeepSeek-V4.1-Flash EXLR8 (k3) | EXLR8 | 3.000 | 388.2 | 0.03864 | 0.03638 | 15.00 | 92.31% | 96.43% |
| 12 | DeepSeek-V4.1-Flash EXLR8 (2.93 bpw) | EXLR8 | 2.925 | 383.4 | 0.04169 | 0.03868 | 15.98 | 91.88% | 96.21% |
| 13 | DeepSeek-V4.1-Flash EXLR8 (2.85 bpw) | EXLR8 | 2.846 | 378.4 | 0.04408 | 0.04046 | 16.68 | 91.54% | 96.03% |
| 14 | SAGE REXL3 2.84bpw (2x Spark) | EXL3 | 2.840 | 383.1 | 0.04701 | 0.04459 | 18.01 | 91.46% | 95.64% |
| 15 | OpenferenceLabs Q4_K_M | GGUF | 4.844 | 414.3 | 0.04447 | 0.04163 | 18.42 | 91.64% | 95.92% |
| 16 | magnitudedev IQ3_XXS | GGUF | 3.062 | 303.5 | 0.06212 | 0.05856 | 18.85 | 90.21% | 94.31% |
| 17 | Mia-AiLab EXL3 v3 (2.92bpw) | EXL3 | 2.900 | 387.1 | 0.05156 | 0.04826 | 19.96 | 90.92% | 95.29% |
| 18 | DeepSeek-V4.1-Flash EXLR8 (2.55 bpw) | EXLR8 | 2.546 | 359.4 | 0.05632 | 0.05097 | 20.24 | 90.34% | 95.03% |
| 19 | DeepSeek-V4.1-Flash EXLR8 (k2p5) | EXLR8 | 2.500 | 356.5 | 0.05690 | 0.05280 | 20.29 | 90.62% | 94.86% |
| 20 | Unsloth UD-Q2_K_XL | GGUF | 2.813 | 311.8 | 0.06774 | 0.06431 | 21.12 | 89.63% | 93.77% |
| 21 | micachi EXL3 2.8bpw | EXL3 | 2.772 | 378.6 | 0.05650 | 0.05152 | 21.39 | 90.51% | 94.98% |
| 22 | **Ciru CVQ v2.3 (2.58 bpw MoE, W8 head) †** | CVQ | 2.580 | 369.4 | 0.06203 | 0.05872 | **22.91** | 90.33% | 94.30% |
| 23 | AtomicChat AD-Q2_K | GGUF | 3.031 | 303.3 | 0.07974 | 0.07456 | 24.18 | 88.86% | 92.82% |
| 24 | AtomicChat AD-IQ2_XS | GGUF | 2.763 | 286.2 | 0.09132 | 0.08597 | 26.14 | 88.15% | 91.76% |
| 25 | Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw) | EXL3 | 2.500 | 360.1 | 0.07378 | 0.06834 | 26.57 | 89.21% | 93.39% |
| 26 | Unsloth UD-IQ2_XXS | GGUF | 2.309 | 279.8 | 0.10572 | 0.09955 | 29.58 | 87.08% | 90.52% |
| 27 | AtomicChat GSQ-RCO IQ2_XS | GGUF | 2.579 | 272.1 | 0.11003 | 0.10349 | 29.94 | 86.90% | 90.17% |
| 28 | AtomicChat GSQ-RCO Q2_K-Fast | GGUF | 2.749 | 282.8 | 0.10629 | 0.09882 | 30.06 | 86.88% | 90.59% |
| 29 | Project Maya-M | GGUF | 2.396 | 310.4 | 0.10229 | 0.09489 | 31.75 | 87.35% | 90.95% |
| 30 | DeepSeek-V4.1-Flash EXLR8 (k2) | EXLR8 | 2.000 | 324.9 | 0.09817 | 0.08983 | 31.89 | 87.37% | 91.41% |
| 31 | Xylolabs 256GB | GGUF | 2.206 | 208.3 | 0.15688 | 0.14466 | 32.67 | 84.71% | 86.53% |
| 32 | Unsloth UD-IQ1_M | GGUF | 1.946 | 233.2 | 0.15791 | 0.14737 | 36.83 | 84.41% | 86.30% |
| 33 | magnitudedev IQ2_XXS | GGUF | 1.938 | 231.7 | 0.17311 | 0.15902 | 40.11 | 84.00% | 85.30% |
| 34 | OpenferenceLabs Q3_K_M | GGUF | 3.808 | 323.6 | 0.12499 | 0.11809 | 40.44 | 85.88% | 88.86% |
| 35 | Project Maya-S | GGUF | 2.062 | 289.3 | 0.14590 | 0.13516 | 42.20 | 84.74% | 87.36% |
| 36 | **HTR-W1.1 1.65 (lm4 Engram) *** | HTR | 1.645 | 213.9 | 0.21598 | 0.18558 | **46.20** | 81.88% | 83.06% |
| 37 | AtomicChat AD-IQ1_M | GGUF | 2.087 | 243.5 | 0.20041 | 0.18480 | 48.81 | 82.77% | 83.13% |
| 38 | AtomicChat GSQ-RCO IQ2_XXS | GGUF | 1.944 | 231.9 | 0.21208 | 0.19473 | 49.18 | 82.04% | 82.31% |
| 39 | **HTR-W1.1 1.55 (lm4 Engram) *** | HTR | 1.552 | 208.0 | 0.23650 | 0.20439 | **49.19** | 81.20% | 81.51% |
| 40 | Unsloth UD-IQ1_S | GGUF | 1.696 | 217.0 | 0.22760 | 0.20872 | 49.38 | 81.50% | 81.16% |
| 41 | kaitchup dondon IQ1_S | GGUF | 1.650 | 215.9 | 0.26856 | 0.25112 | 57.98 | 80.23% | 77.79% |
| 42 | AtomicChat GSQ-RCO IQ1_M | GGUF | 1.686 | 215.6 | 0.28062 | 0.26189 | 60.50 | 79.41% | 76.96% |
| 43 | SAGE REXL3 1.55bpw (1x Spark) | EXL3 | 1.544 | 298.3 | 0.22246 | 0.21205 | 66.35 | 81.74% | 80.89% |
| 44 | Project Maya-XS | GGUF | 1.613 | 259.0 | 0.27404 | 0.25122 | 70.98 | 79.44% | 77.79% |
| 45 | Mia-AiLab EXL3 One-DGX-Spark (1.55bpw) | EXL3 | 1.550 | 297.3 | 0.28794 | 0.26721 | 85.61 | 79.16% | 76.55% |
| 46 | OpenferenceLabs Q2_K | GGUF | 2.896 | 246.5 | 0.56705 | 0.52850 | 139.78 | 70.76% | 58.95% |

#### 7. Top-1 Teacher Agreement vs Mean KL Divergence (All 46 Models)
![QuantMark Top-1 vs KL Divergence](charts/11_quantmark_top1_vs_kl.png)

Across all **45 exact full-vocab `fp64` KL models** on QuantMark, Top-1 agreement and KL divergence follow an extraordinarily tight curve:

- Fit (`n = 45`): **`Top-1% = 99.8202 − 38.6123 · √KL`** (`R² = 0.9988`, `Spearman ρ = -0.9987`)
- Our three exact RunPod HTR-W1.1 measurements land directly on the global QuantMark curve:

| Model | Disk (GiB) | Routed bpw | Top-1 ↑ | Top-5 ↑ | Exact KL (fp64) ↓ | Curve-Implied KL | Δ NLL | Student PPL (Teacher `5.1767`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HTR-W1.1 3.125 (lm4 Engram)** | `307.6` | `3.125` | **`92.05%`** | `99.74%` | **`0.0390`** | `0.0405` | `+0.0041` | `5.1980` |
| **HTR-W1.1 1.65 (lm4 Engram)** | `213.9` | `1.645` | **`81.88%`** | `97.23%` | **`0.2160`** | `0.2158` | `+0.1170` | `5.8190` |
| **HTR-W1.1 1.55 (lm4 Engram)** | `208.0` | `1.552` | **`81.20%`** | `96.82%` | **`0.2365`** | `0.2326` | `+0.1278` | `5.8823` |

---

## Part 2: KLD4 6-Domain Full-Vocab Benchmark (HTR vs EXL3)

## Models Evaluated

| Model | Routed bpw | Engram Evaluated | Hugging Face Repo | Raw Report |
|---|---:|---|---|---|
| **HTR K3Plus** | `3.125` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW) | [`data/k3plus_kld4_report.json`](data/k3plus_kld4_report.json) |
| **HTR 1.65** | `1.645` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW) | [`data/k165_kld4_report.json`](data/k165_kld4_report.json) |
| **HTR 1.55v1** | `1.552` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW) | [`data/k155_v1_control_kld4_report.json`](data/k155_v1_control_kld4_report.json) |
| **SAGE 1.55** | `1.550` | raw FP8 (~189 GiB) | [`vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw`](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | [`data/vcruz305_sage_rexl3_155_kld4_report.json`](data/vcruz305_sage_rexl3_155_kld4_report.json) |
| **Mia 1.55** | `1.550` | raw FP8 (~189 GiB) | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | [`data/mia_exl3_155_fp8_engram_kld4_report.json`](data/mia_exl3_155_fp8_engram_kld4_report.json) |
| **tekosML 1.60** | `1.600` | raw FP8 (~189 GiB) | [`tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`](https://huggingface.co/tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw) | [`data/tekosml_exl3_160_kld4_report.json`](data/tekosml_exl3_160_kld4_report.json) |

## Overall 6-Domain Comparison (`6DOM_OVERALL`)

### Overlap-Free (`182,043` scored tokens, Teacher PPL = `3.664`)

| Model | Mean KL ↓ | KL vs `1.55v1` | p50 KL ↓ | p95 KL ↓ | p99 KL ↓ | Top-1 ↑ | Top-5 ↑ | Student PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **HTR K3Plus** | `0.0695` | `-66.2%` | `0.0039` | `0.235` | `1.211` | `92.68%` | `99.30%` | `3.668` |
| **HTR 1.65** | `0.1829` | `-11.0%` | `0.0141` | `0.884` | `2.467` | `86.62%` | `97.64%` | `4.076` |
| **HTR 1.55v1** | `0.2055` | baseline | `0.0156` | `1.002` | `2.748` | `85.88%` | `97.33%` | `4.041` |
| **SAGE 1.55** | `0.2836` | `+38.0%` | `0.0320` | `1.353` | `3.442` | `83.03%` | `96.19%` | `4.081` |
| **Mia 1.55** | `0.3186` | `+55.1%` | `0.0289` | `1.574` | `3.763` | `82.13%` | `95.59%` | `4.341` |
| **tekosML 1.60** | `0.3690` | `+79.6%` | `0.0527` | `1.741` | `4.252` | `80.44%` | `95.06%` | `4.350` |

### Standard (`196,540` scored tokens, Teacher PPL = `3.723`)

| Model | Mean KL ↓ | p50 KL ↓ | p95 KL ↓ | p99 KL ↓ | Top-1 ↑ | Top-5 ↑ | Student PPL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HTR K3Plus** | `0.0738` | `0.0036` | `0.267` | `1.305` | `92.47%` | `99.20%` | `3.730` |
| **HTR 1.65** | `0.1823` | `0.0126` | `0.889` | `2.465` | `86.74%` | `97.62%` | `4.106` |
| **HTR 1.55v1** | `0.2036` | `0.0139` | `0.998` | `2.735` | `86.02%` | `97.33%` | `4.071` |
| **SAGE 1.55** | `0.2838` | `0.0292` | `1.365` | `3.467` | `83.16%` | `96.17%` | `4.066` |
| **Mia 1.55** | `0.3193` | `0.0263` | `1.589` | `3.872` | `82.32%` | `95.58%` | `4.309` |
| **tekosML 1.60** | `0.3831` | `0.0488` | `1.821` | `4.613` | `80.48%` | `94.91%` | `4.259` |

## Visual Comparisons

### 1. Overall 6-Domain Dashboard
![Overall 6-Domain KLD4 Comparison](charts/01_overall_dashboard.png)

### 2. Per-Domain Breakdown (Mean KL & Top-1 %)
![Per-Domain KLD4 Breakdown](charts/02_per_domain_breakdown.png)

### 3. Bits-per-Weight Efficiency Frontier & Fidelity Map
![Bits-per-Weight Efficiency Frontier](charts/03_bpw_efficiency_frontier.png)

### 4. Typical-Token & Tail KL Fidelity (p50 / p95 / p99)
![Tail Fidelity Quantiles](charts/04_tail_fidelity_quantiles.png)

## Per-Domain Breakdown (Overlap-Free)

### Mean KL Divergence ↓

| Domain | **HTR K3Plus** | **HTR 1.65** | **HTR 1.55v1** | **SAGE 1.55** | **Mia 1.55** | **tekosML 1.60** |
|---|---:|---:|---:|---:|---:|---:|
| Agentic 4K | `0.3070` | `0.3646` | `0.4081` | `0.5450` | `0.5117` | `0.6799` |
| Code 4K | `0.0235` | `0.0535` | `0.0561` | `0.1098` | `0.0914` | `0.1689` |
| Factual 2K | `0.0557` | `0.2009` | `0.2168` | `0.2902` | `0.3595` | `0.5074` |
| Reasoning 2K | `0.0106` | `0.0254` | `0.0258` | `0.0465` | `0.0335` | `0.0574` |
| Long Doc 8K | `0.0313` | `0.0941` | `0.1017` | `0.1740` | `0.1691` | `0.2550` |
| Multilingual 2K | `0.0581` | `0.4048` | `0.4751` | `0.6028` | `0.7885` | `0.6276` |
| `5DOM_STANDARD` | `0.0360` | `0.1572` | `0.1769` | `0.2466` | `0.2913` | `0.3251` |
| `6DOM_OVERALL` | `0.0695` | `0.1829` | `0.2055` | `0.2836` | `0.3186` | `0.3690` |

### Top-1 Teacher Agreement (%) ↑

| Domain | **HTR K3Plus** | **HTR 1.65** | **HTR 1.55v1** | **SAGE 1.55** | **Mia 1.55** | **tekosML 1.60** |
|---|---:|---:|---:|---:|---:|---:|
| Agentic 4K | `84.70%` | `81.66%` | `81.52%` | `77.03%` | `77.60%` | `73.80%` |
| Code 4K | `97.33%` | `96.00%` | `95.75%` | `93.85%` | `94.41%` | `91.90%` |
| Factual 2K | `92.07%` | `84.79%` | `84.52%` | `82.08%` | `79.42%` | `75.04%` |
| Reasoning 2K | `97.24%` | `95.26%` | `95.18%` | `93.71%` | `94.44%` | `93.31%` |
| Long Doc 8K | `93.31%` | `88.36%` | `87.61%` | `84.69%` | `84.82%` | `81.74%` |
| Multilingual 2K | `89.31%` | `72.79%` | `70.04%` | `65.78%` | `61.57%` | `65.55%` |
| `5DOM_STANDARD` | `93.81%` | `87.32%` | `86.49%` | `83.88%` | `82.77%` | `81.38%` |
| `6DOM_OVERALL` | `92.68%` | `86.62%` | `85.88%` | `83.03%` | `82.13%` | `80.44%` |

### Student Perplexity ↓

| Domain | Teacher | **HTR K3Plus** | **HTR 1.65** | **HTR 1.55v1** | **SAGE 1.55** | **Mia 1.55** | **tekosML 1.60** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Agentic 4K | `8.970` | `8.288` | `9.762` | `8.469` | `6.941` | `8.377` | `7.170` |
| Code 4K | `1.379` | `1.390` | `1.430` | `1.431` | `1.498` | `1.473` | `1.585` |
| Factual 2K | `3.697` | `3.799` | `4.292` | `4.333` | `4.559` | `4.895` | `5.568` |
| Reasoning 2K | `2.094` | `2.093` | `2.097` | `2.091` | `2.101` | `2.102` | `2.111` |
| Long Doc 8K | `3.030` | `3.068` | `3.234` | `3.232` | `3.399` | `3.393` | `3.635` |
| Multilingual 2K | `10.218` | `10.365` | `13.665` | `14.269` | `14.942` | `17.574` | `15.157` |
| `5DOM_STANDARD` | `3.229` | `3.269` | `3.603` | `3.640` | `3.786` | `3.956` | `4.053` |
| `6DOM_OVERALL` | `3.664` | `3.668` | `4.076` | `4.041` | `4.081` | `4.341` | `4.350` |

## Methodology & Parity Verification

- **Evaluation set:** `eval_6domain_disjoint.npz` (`sha256: c4dabf0c076951a4a2027faaac2f712e9c762b20cf3e1f0982bf64fcc5634e86`, `196,608` tokens total / `196,540` scored standard / `182,043` overlap-free).
- **Overlap mask:** excludes any target token falling inside an exact `>=32`-token span shared with `calib_v4_8m_maca.npz` (`sha256` prefix `40af8c98`).
- **KL scoring:** full-vocab (`129,280`) `float64` KL divergence computed from raw `float32` logits against cached official FP8/FP4 teacher hidden states (`TP=8` on 8× A100-SXM4-80GB).
- **Top-5 metric:** `top5_pct` = teacher argmax appears inside student top-5 (legacy set-overlap is preserved in each JSON as `top5_set_overlap_pct`).
- **EXL3 dequantization parity:** `EXL3_INT8_PREFILL=0`; `LinearEXL3.get_weight_tensor().T` parity verified at `cos >= 0.9999996`, and teacher non-routed dense cosine similarity verified at `cos >= 0.9991` before every run.
- **Scripts:** [`scripts/eval_kld4_mia_exl3.py`](scripts/eval_kld4_mia_exl3.py) and [`scripts/eval_kld4_exl3_multi.py`](scripts/eval_kld4_exl3_multi.py).

## Reproducing the Charts

```bash
python3 -m pip install matplotlib numpy
python3 scripts/make_charts.py
python3 scripts/make_quantmark_charts.py
python3 scripts/make_size_x_kl_charts.py
```
