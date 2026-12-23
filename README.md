# DeepSeek-V4.1-Flash-1214 — HTR Quant Comparisons

Two complementary benchmarks comparing **HTR-W1.1** quantizations (`1.55`, `1.65`, `3.125`) against the broader **DeepSeek-V4.1-Flash-1214** community ecosystem (**EXLR8**, **EXL3 / SAGE-REXL3**, and **GGUF**):

1. **QuantMark 45-Model Comparison** — 42 public [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark) receipts + 3 HTR-W1.1 builds on the 70-row public teacher pack (`71,874` scored tokens).
2. **KLD4 6-Domain Full-Vocab Benchmark (HTR vs EXL3)** — exact full-vocab `fp64` KL divergence against cached official FP8/FP4 teacher hidden states (`182,043` overlap-free tokens) vs `SAGE 1.55`, `Mia 1.55`, and `tekosML 1.60`.

![DeepSeek-V4.1-Flash-1214 Full-Range Fidelity Map](charts/00_full_range_fidelity_map.png)

### Key Takeaways

- **HTR 1.55v1 (`1.552 bpw`)** cuts 6-domain overlap-free KL by **-27.5% vs SAGE**, **-35.5% vs Mia**, and **-44.3% vs tekosML** (`0.2055` vs `0.2836` / `0.3186` / `0.3690`).
- **Beats all three EXL3 releases on every single one of the 6 domains** across both Mean KL and Top-1 teacher agreement.
- **Stronger even with compressed Engram:** all three HTR builds were evaluated with **4-bit `lm4` Engram (~103 GiB)**, whereas all three community EXL3 builds were evaluated with lossless **raw FP8 Engram (~189 GiB)**.
- **Reference Hessians published:** dense (`41` files incl. `head.safetensors`) + surviving MoE (`24` files across layers `12, 19, 20, 21, 22, 28`) + routing stats are available at [hstolte/DeepSeek-V4.1-Flash-1214-MaCa-Hessians](https://huggingface.co/datasets/hstolte/DeepSeek-V4.1-Flash-1214-MaCa-Hessians).

---

## Part 1: QuantMark 45-Model Comparison (HTR vs EXLR8, EXL3 & GGUF)

Evaluated on the [`kindlingai/quantmark`](https://github.com/kindlingai/quantmark) public **DS41 `fast_core`** pack (`70` rows, `71,874` scored tokens across 10 domains) against teacher `deepseek-ai/DeepSeek-V4.1-Flash-1214@1589ebaad349c28fa53ee02584ff0b48c1728522`.

> **Methodological Note (Read This First):**
> - **Top-1 Teacher Match Rate is 100% exact apples-to-apples** across all 45 models (argmax does not depend on tail mass).
> - **Mean KL (`*`)** for HTR-W1.1 builds is the **top-20 intersection-tail KL lower bound** (computed via Kindling's own `_compute_intersection_tail_kl_lower_bound()` because the public pack only ships the teacher's top-20 logprobs + tail mass, not all 129,280 vocab logits). Community QuantMark receipts report **exact full-vocab `fp64` KL**. Therefore, HTR KL values marked `*` are strictly `≤` their exact full-vocab KL.

### Key QuantMark Takeaways

- **HTR-W1.1 3.125 (`307.6 GiB`)**: **`91.84%`** exact Top-1 (**#12 / 45 overall**) — beats `Unsloth UD-Q2_K_XL` (`311.8 GiB`, `89.63%`) by **`+2.21 pts`** while being `4.2 GiB` smaller, and essentially matches `EXLR8 2.93bpw` (`383.4 GiB`, `91.88%`) while being **`75.8 GiB` smaller on disk**.
- **HTR-W1.1 1.65 (`213.9 GiB`)**: **`81.82%`** exact Top-1 (**#37 / 45 overall**, **#1 among all 8 models `≤ 1.75` routed bpw**), edging `SAGE REXL3 1.55` (`298.3 GiB`, `81.74%`) at **`84.4 GiB` smaller** and beating `Unsloth UD-IQ1_S` (`217.0 GiB`, `81.50%`).
- **HTR-W1.1 1.55 (`208.0 GiB`)**: **`81.11%`** exact Top-1 (**#40 / 45 overall**) — the **smallest total disk footprint on the entire 45-model board**.

### QuantMark Visual Comparisons

#### 1. Full 45-Model Leaderboard (Exact Top-1 Match Rate)
![QuantMark Full 45-Model Leaderboard](charts/05_quantmark_full_leaderboard_top1.png)

#### 2. Storage Efficiency Frontier (Total Disk Footprint vs Top-1)
![QuantMark Disk Footprint Pareto Frontier](charts/06_quantmark_disk_size_pareto.png)

#### 3. Routed MoE bpw Frontier (with ≤ 1.75 bpw Zoom Inset)
![QuantMark Routed bpw Frontier](charts/07_quantmark_routed_bpw_frontier.png)

#### 4. Per-Domain KL Heatmap (10 Domains, Tier-Matched Neighbors)
![QuantMark Per-Domain Comparison Heatmap](charts/08_quantmark_per_domain_comparison.png)

#### 5. Size vs KL Divergence Pareto Frontier (`DISK_GiB` vs `KL*`)
![QuantMark Disk Size vs KL Pareto Frontier](charts/09_quantmark_disk_vs_kl_pareto.png)

#### 6. Size × KL* Efficiency Ranking (All 45 Models)
![QuantMark Size x KL Efficiency Ranking](charts/10_quantmark_size_x_kl_ranking.png)

### Size × KL* Efficiency Tables (Lower is Better)

> `*` = HTR-W1.1 `KL` is the top-20 intersection-tail lower bound (`<=` exact full-vocab `fp64` KL). Exact full-vocab RunPod rerun is in progress / pending.

<details>
<summary><strong>Full 45-Model Table — Ranked by DISK_GiB × KL*</strong> (HTR-W1.1 3.125: <strong>#6 / 45</strong>, 1.65: #31, 1.55: #32)</summary>

| Rank | Model | Format | Disk (GiB) | Routed bpw | Top-1 ↑ | KL* ↓ | DISK×KL* ↓ | BPW×KL* ↓ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | [AtomicChat AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.3` | `4.250` | `94.63%` | `0.0203` | `8.18` | `0.0862` |
| 2 | [Xylolabs MXFP4_MOE](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.2` | `4.250` | `94.63%` | `0.0204` | `8.22` | `0.0866` |
| 3 | [mxxm-t MXFP4](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `375.8` | `4.250` | `94.35%` | `0.0228` | `8.56` | `0.0968` |
| 4 | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `472.0` | `4.250` | `94.63%` | `0.0192` | `9.06` | `0.0816` |
| 5 | [mxxm-t MXFP4-E8](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `473.1` | `4.250` | `94.63%` | `0.0198` | `9.35` | `0.0840` |
| 6 | [**HTR-W1.1 3.125 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW) | `htr` | `307.6` | `3.125` | `91.84%` | `0.0304*` | `9.36*` | `0.0951*` |
| 7 | [DeepSeek-V4.1-Flash EXLR8 (k4)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `451.4` | `4.000` | `93.85%` | `0.0245` | `11.05` | `0.0979` |
| 8 | [Unsloth UD-Q3_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `457.5` | `3.997` | `93.75%` | `0.0246` | `11.26` | `0.0984` |
| 9 | [Unsloth UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `394.5` | `3.729` | `93.14%` | `0.0296` | `11.70` | `0.1105` |
| 10 | [AtomicChat AD-Q3_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `349.5` | `3.763` | `92.78%` | `0.0347` | `12.13` | `0.1306` |
| 11 | [DeepSeek-V4.1-Flash EXLR8 (k3)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `388.2` | `3.000` | `92.31%` | `0.0386` | `15.00` | `0.1159` |
| 12 | [DeepSeek-V4.1-Flash EXLR8 (2.93 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `383.4` | `2.925` | `91.88%` | `0.0417` | `15.98` | `0.1219` |
| 13 | [DeepSeek-V4.1-Flash EXLR8 (2.85 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `378.4` | `2.846` | `91.54%` | `0.0441` | `16.68` | `0.1255` |
| 14 | [SAGE REXL3 2.84bpw (2x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw) | `exl3` | `383.1` | `2.840` | `91.46%` | `0.0470` | `18.01` | `0.1335` |
| 15 | [OpenferenceLabs Q4_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `414.3` | `4.844` | `91.64%` | `0.0445` | `18.42` | `0.2154` |
| 16 | [magnitudedev IQ3_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.5` | `3.062` | `90.21%` | `0.0621` | `18.85` | `0.1902` |
| 17 | [Mia-AiLab EXL3 v3 (2.92bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | `exl3` | `387.1` | `2.900` | `90.92%` | `0.0516` | `19.96` | `0.1495` |
| 18 | [DeepSeek-V4.1-Flash EXLR8 (2.55 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `359.4` | `2.546` | `90.34%` | `0.0563` | `20.24` | `0.1434` |
| 19 | [DeepSeek-V4.1-Flash EXLR8 (k2p5)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `356.5` | `2.500` | `90.62%` | `0.0569` | `20.29` | `0.1423` |
| 20 | [Unsloth UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `311.8` | `2.813` | `89.63%` | `0.0677` | `21.12` | `0.1906` |
| 21 | [micachi EXL3 2.8bpw](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | `exl3` | `378.6` | `2.772` | `90.51%` | `0.0565` | `21.39` | `0.1566` |
| 22 | [AtomicChat AD-Q2_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.3` | `3.031` | `88.86%` | `0.0797` | `24.18` | `0.2417` |
| 23 | [AtomicChat AD-IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `286.2` | `2.763` | `88.15%` | `0.0913` | `26.14` | `0.2523` |
| 24 | [Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000) | `exl3` | `360.1` | `2.500` | `89.21%` | `0.0738` | `26.57` | `0.1845` |
| 25 | [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `279.8` | `2.309` | `87.08%` | `0.1057` | `29.58` | `0.2441` |
| 26 | [AtomicChat GSQ-RCO IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `272.1` | `2.579` | `86.90%` | `0.1100` | `29.94` | `0.2838` |
| 27 | [AtomicChat GSQ-RCO Q2_K-Fast](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `282.8` | `2.749` | `86.88%` | `0.1063` | `30.06` | `0.2922` |
| 28 | [Project Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `310.4` | `2.396` | `87.35%` | `0.1023` | `31.75` | `0.2451` |
| 29 | [DeepSeek-V4.1-Flash EXLR8 (k2)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `324.9` | `2.000` | `87.37%` | `0.0982` | `31.89` | `0.1963` |
| 30 | [Xylolabs 256GB](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `208.3` | `2.206` | `84.71%` | `0.1569` | `32.67` | `0.3460` |
| 31 | [**HTR-W1.1 1.65 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW) | `htr` | `213.9` | `1.645` | `81.82%` | `0.1568*` | `33.55*` | `0.2580*` |
| 32 | [**HTR-W1.1 1.55 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW) | `htr` | `208.0` | `1.552` | `81.11%` | `0.1704*` | `35.44*` | `0.2644*` |
| 33 | [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `233.2` | `1.946` | `84.41%` | `0.1579` | `36.83` | `0.3073` |
| 34 | [magnitudedev IQ2_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `231.7` | `1.938` | `84.00%` | `0.1731` | `40.11` | `0.3354` |
| 35 | [OpenferenceLabs Q3_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `323.6` | `3.808` | `85.88%` | `0.1250` | `40.44` | `0.4760` |
| 36 | [Project Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `289.3` | `2.062` | `84.74%` | `0.1459` | `42.20` | `0.3009` |
| 37 | [AtomicChat AD-IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `243.5` | `2.087` | `82.77%` | `0.2004` | `48.81` | `0.4183` |
| 38 | [AtomicChat GSQ-RCO IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `231.9` | `1.944` | `82.04%` | `0.2121` | `49.18` | `0.4122` |
| 39 | [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `217.0` | `1.696` | `81.50%` | `0.2276` | `49.38` | `0.3860` |
| 40 | [kaitchup dondon IQ1_S](https://huggingface.co/kaitchup/DeepSeek-V4.1-Flash-1214-dondon-GGUF) | `gguf` | `215.9` | `1.650` | `80.23%` | `0.2686` | `57.98` | `0.4431` |
| 41 | [AtomicChat GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `215.6` | `1.686` | `79.41%` | `0.2806` | `60.50` | `0.4731` |
| 42 | [SAGE REXL3 1.55bpw (1x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | `exl3` | `298.3` | `1.544` | `81.74%` | `0.2225` | `66.35` | `0.3434` |
| 43 | [Project Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `259.0` | `1.613` | `79.44%` | `0.2740` | `70.98` | `0.4419` |
| 44 | [Mia-AiLab EXL3 One-DGX-Spark (1.55bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | `exl3` | `297.3` | `1.550` | `79.16%` | `0.2879` | `85.61` | `0.4463` |
| 45 | [OpenferenceLabs Q2_K](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `246.5` | `2.896` | `70.76%` | `0.5671` | `139.78` | `1.6421` |

</details>

<details>
<summary><strong>Full 45-Model Table — Ranked by RTD_BPW × KL*</strong> (HTR-W1.1 3.125: <strong>#5 / 45</strong>, 1.65: #28, 1.55: #29)</summary>

| Rank | Model | Format | Disk (GiB) | Routed bpw | Top-1 ↑ | KL* ↓ | DISK×KL* ↓ | BPW×KL* ↓ |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `472.0` | `4.250` | `94.63%` | `0.0192` | `9.06` | `0.0816` |
| 2 | [mxxm-t MXFP4-E8](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `473.1` | `4.250` | `94.63%` | `0.0198` | `9.35` | `0.0840` |
| 3 | [AtomicChat AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.3` | `4.250` | `94.63%` | `0.0203` | `8.18` | `0.0862` |
| 4 | [Xylolabs MXFP4_MOE](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.2` | `4.250` | `94.63%` | `0.0204` | `8.22` | `0.0866` |
| 5 | [**HTR-W1.1 3.125 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW) | `htr` | `307.6` | `3.125` | `91.84%` | `0.0304*` | `9.36*` | `0.0951*` |
| 6 | [mxxm-t MXFP4](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `375.8` | `4.250` | `94.35%` | `0.0228` | `8.56` | `0.0968` |
| 7 | [DeepSeek-V4.1-Flash EXLR8 (k4)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `451.4` | `4.000` | `93.85%` | `0.0245` | `11.05` | `0.0979` |
| 8 | [Unsloth UD-Q3_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `457.5` | `3.997` | `93.75%` | `0.0246` | `11.26` | `0.0984` |
| 9 | [Unsloth UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `394.5` | `3.729` | `93.14%` | `0.0296` | `11.70` | `0.1105` |
| 10 | [DeepSeek-V4.1-Flash EXLR8 (k3)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `388.2` | `3.000` | `92.31%` | `0.0386` | `15.00` | `0.1159` |
| 11 | [DeepSeek-V4.1-Flash EXLR8 (2.93 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `383.4` | `2.925` | `91.88%` | `0.0417` | `15.98` | `0.1219` |
| 12 | [DeepSeek-V4.1-Flash EXLR8 (2.85 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `378.4` | `2.846` | `91.54%` | `0.0441` | `16.68` | `0.1255` |
| 13 | [AtomicChat AD-Q3_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `349.5` | `3.763` | `92.78%` | `0.0347` | `12.13` | `0.1306` |
| 14 | [SAGE REXL3 2.84bpw (2x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw) | `exl3` | `383.1` | `2.840` | `91.46%` | `0.0470` | `18.01` | `0.1335` |
| 15 | [DeepSeek-V4.1-Flash EXLR8 (k2p5)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `356.5` | `2.500` | `90.62%` | `0.0569` | `20.29` | `0.1423` |
| 16 | [DeepSeek-V4.1-Flash EXLR8 (2.55 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `359.4` | `2.546` | `90.34%` | `0.0563` | `20.24` | `0.1434` |
| 17 | [Mia-AiLab EXL3 v3 (2.92bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | `exl3` | `387.1` | `2.900` | `90.92%` | `0.0516` | `19.96` | `0.1495` |
| 18 | [micachi EXL3 2.8bpw](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | `exl3` | `378.6` | `2.772` | `90.51%` | `0.0565` | `21.39` | `0.1566` |
| 19 | [Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000) | `exl3` | `360.1` | `2.500` | `89.21%` | `0.0738` | `26.57` | `0.1845` |
| 20 | [magnitudedev IQ3_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.5` | `3.062` | `90.21%` | `0.0621` | `18.85` | `0.1902` |
| 21 | [Unsloth UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `311.8` | `2.813` | `89.63%` | `0.0677` | `21.12` | `0.1906` |
| 22 | [DeepSeek-V4.1-Flash EXLR8 (k2)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `324.9` | `2.000` | `87.37%` | `0.0982` | `31.89` | `0.1963` |
| 23 | [OpenferenceLabs Q4_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `414.3` | `4.844` | `91.64%` | `0.0445` | `18.42` | `0.2154` |
| 24 | [AtomicChat AD-Q2_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.3` | `3.031` | `88.86%` | `0.0797` | `24.18` | `0.2417` |
| 25 | [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `279.8` | `2.309` | `87.08%` | `0.1057` | `29.58` | `0.2441` |
| 26 | [Project Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `310.4` | `2.396` | `87.35%` | `0.1023` | `31.75` | `0.2451` |
| 27 | [AtomicChat AD-IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `286.2` | `2.763` | `88.15%` | `0.0913` | `26.14` | `0.2523` |
| 28 | [**HTR-W1.1 1.65 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW) | `htr` | `213.9` | `1.645` | `81.82%` | `0.1568*` | `33.55*` | `0.2580*` |
| 29 | [**HTR-W1.1 1.55 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW) | `htr` | `208.0` | `1.552` | `81.11%` | `0.1704*` | `35.44*` | `0.2644*` |
| 30 | [AtomicChat GSQ-RCO IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `272.1` | `2.579` | `86.90%` | `0.1100` | `29.94` | `0.2838` |
| 31 | [AtomicChat GSQ-RCO Q2_K-Fast](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `282.8` | `2.749` | `86.88%` | `0.1063` | `30.06` | `0.2922` |
| 32 | [Project Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `289.3` | `2.062` | `84.74%` | `0.1459` | `42.20` | `0.3009` |
| 33 | [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `233.2` | `1.946` | `84.41%` | `0.1579` | `36.83` | `0.3073` |
| 34 | [magnitudedev IQ2_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `231.7` | `1.938` | `84.00%` | `0.1731` | `40.11` | `0.3354` |
| 35 | [SAGE REXL3 1.55bpw (1x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | `exl3` | `298.3` | `1.544` | `81.74%` | `0.2225` | `66.35` | `0.3434` |
| 36 | [Xylolabs 256GB](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `208.3` | `2.206` | `84.71%` | `0.1569` | `32.67` | `0.3460` |
| 37 | [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `217.0` | `1.696` | `81.50%` | `0.2276` | `49.38` | `0.3860` |
| 38 | [AtomicChat GSQ-RCO IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `231.9` | `1.944` | `82.04%` | `0.2121` | `49.18` | `0.4122` |
| 39 | [AtomicChat AD-IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `243.5` | `2.087` | `82.77%` | `0.2004` | `48.81` | `0.4183` |
| 40 | [Project Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `259.0` | `1.613` | `79.44%` | `0.2740` | `70.98` | `0.4419` |
| 41 | [kaitchup dondon IQ1_S](https://huggingface.co/kaitchup/DeepSeek-V4.1-Flash-1214-dondon-GGUF) | `gguf` | `215.9` | `1.650` | `80.23%` | `0.2686` | `57.98` | `0.4431` |
| 42 | [Mia-AiLab EXL3 One-DGX-Spark (1.55bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | `exl3` | `297.3` | `1.550` | `79.16%` | `0.2879` | `85.61` | `0.4463` |
| 43 | [AtomicChat GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `215.6` | `1.686` | `79.41%` | `0.2806` | `60.50` | `0.4731` |
| 44 | [OpenferenceLabs Q3_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `323.6` | `3.808` | `85.88%` | `0.1250` | `40.44` | `0.4760` |
| 45 | [OpenferenceLabs Q2_K](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `246.5` | `2.896` | `70.76%` | `0.5671` | `139.78` | `1.6421` |

</details>


#### 7. Top-1 Teacher Agreement vs Mean KL Divergence (All 45 Models)
![QuantMark Top-1 vs KL Divergence](charts/11_quantmark_top1_vs_kl.png)

Across the **42 exact full-vocab community receipts** on QuantMark, Top-1 agreement and KL divergence follow an exceptionally tight monotonic relationship (`Spearman ρ = -0.9984`, `Pearson r = -0.9677`, **`√KL` linear fit `R² = 0.9987`**):

- Fit (exact community receipts only, `n = 42`): **`Top-1% = 99.8368 − 38.6676 · √KL`**
- **HTR-W1.1*** points sit left of the curve because their published KL values are **top-20 intersection lower bounds** (`<= exact full-vocab KL`):

| Model | Disk (GiB) | Routed bpw | Top-1 ↑ | Reported KL* (top-20 LB) | Curve-Implied Exact KL | Δ (LB − Implied) |
|---|---:|---:|---:|---:|---:|---:|
| **HTR-W1.1 3.125 (lm4 Engram)** | `307.6` | `3.125` | **`91.84%`** | `0.0304*` | `~0.0428` | `-0.0124` |
| **HTR-W1.1 1.65 (lm4 Engram)** | `213.9` | `1.645` | **`81.82%`** | `0.1568*` | `~0.2170` | `-0.0602` |
| **HTR-W1.1 1.55 (lm4 Engram)** | `208.0` | `1.552` | **`81.11%`** | `0.1704*` | `~0.2345` | `-0.0641` |

<details>
<summary><strong>Full 45-Model Table — Top-1 vs Mean KL Divergence (Sorted by Top-1)</strong></summary>

| # | Model | Format | Disk (GiB) | Routed bpw | Top-1 ↑ | Mean KL (nats) ↓ | Curve-Implied KL | Δ (KL − Implied) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Unsloth UD-Q4_K_XL | `gguf` | `472.0` | `4.250` | `94.63%` | `0.0192` | `0.0181` | `+0.0011` |
| 2 | Xylolabs MXFP4_MOE | `gguf` | `403.2` | `4.250` | `94.63%` | `0.0204` | `0.0181` | `+0.0023` |
| 3 | AtomicChat AD-MXFP4 | `gguf` | `403.3` | `4.250` | `94.63%` | `0.0203` | `0.0181` | `+0.0021` |
| 4 | mxxm-t MXFP4-E8 | `gguf` | `473.1` | `4.250` | `94.63%` | `0.0198` | `0.0181` | `+0.0016` |
| 5 | mxxm-t MXFP4 | `gguf` | `375.8` | `4.250` | `94.35%` | `0.0228` | `0.0201` | `+0.0026` |
| 6 | EXLR8 (k4) | `exlr8` | `451.4` | `4.000` | `93.85%` | `0.0245` | `0.0240` | `+0.0005` |
| 7 | Unsloth UD-Q3_K_XL | `gguf` | `457.5` | `3.997` | `93.75%` | `0.0246` | `0.0248` | `-0.0001` |
| 8 | Unsloth UD-IQ3_S | `gguf` | `394.5` | `3.729` | `93.14%` | `0.0296` | `0.0300` | `-0.0004` |
| 9 | AtomicChat AD-Q3_K | `gguf` | `349.5` | `3.763` | `92.78%` | `0.0347` | `0.0333` | `+0.0014` |
| 10 | EXLR8 (k3) | `exlr8` | `388.2` | `3.000` | `92.31%` | `0.0386` | `0.0379` | `+0.0007` |
| 11 | EXLR8 (2.93 bpw) | `exlr8` | `383.4` | `2.925` | `91.88%` | `0.0417` | `0.0424` | `-0.0007` |
| 12 | **HTR-W1.1 3.125 (lm4 Engram)** | `htr` | `307.6` | `3.125` | `91.84%` | `0.0304*` | `0.0428` | `-0.0124` |
| 13 | OpenferenceLabs Q4_K_M | `gguf` | `414.3` | `4.844` | `91.64%` | `0.0445` | `0.0449` | `-0.0004` |
| 14 | EXLR8 (2.85 bpw) | `exlr8` | `378.4` | `2.846` | `91.54%` | `0.0441` | `0.0460` | `-0.0020` |
| 15 | SAGE REXL3 2.84bpw (2x Spark) | `exl3` | `383.1` | `2.840` | `91.46%` | `0.0470` | `0.0469` | `+0.0001` |
| 16 | Mia-AiLab EXL3 v3 (2.92bpw) | `exl3` | `387.1` | `2.900` | `90.92%` | `0.0516` | `0.0531` | `-0.0016` |
| 17 | EXLR8 (k2p5) | `exlr8` | `356.5` | `2.500` | `90.62%` | `0.0569` | `0.0569` | `+0.0000` |
| 18 | micachi EXL3 2.8bpw | `exl3` | `378.6` | `2.772` | `90.51%` | `0.0565` | `0.0581` | `-0.0016` |
| 19 | EXLR8 (2.55 bpw) | `exlr8` | `359.4` | `2.546` | `90.34%` | `0.0563` | `0.0603` | `-0.0040` |
| 20 | magnitudedev IQ3_XXS | `gguf` | `303.5` | `3.062` | `90.21%` | `0.0621` | `0.0620` | `+0.0001` |
| 21 | Unsloth UD-Q2_K_XL | `gguf` | `311.8` | `2.813` | `89.63%` | `0.0677` | `0.0697` | `-0.0020` |
| 22 | Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw) | `exl3` | `360.1` | `2.500` | `89.21%` | `0.0738` | `0.0755` | `-0.0017` |
| 23 | AtomicChat AD-Q2_K | `gguf` | `303.3` | `3.031` | `88.86%` | `0.0797` | `0.0806` | `-0.0008` |
| 24 | AtomicChat AD-IQ2_XS | `gguf` | `286.2` | `2.763` | `88.15%` | `0.0913` | `0.0913` | `+0.0000` |
| 25 | EXLR8 (k2) | `exlr8` | `324.9` | `2.000` | `87.37%` | `0.0982` | `0.1039` | `-0.0058` |
| 26 | Project Maya-M | `gguf` | `310.4` | `2.396` | `87.35%` | `0.1023` | `0.1044` | `-0.0021` |
| 27 | Unsloth UD-IQ2_XXS | `gguf` | `279.8` | `2.309` | `87.08%` | `0.1057` | `0.1088` | `-0.0031` |
| 28 | AtomicChat GSQ-RCO IQ2_XS | `gguf` | `272.1` | `2.579` | `86.90%` | `0.1100` | `0.1119` | `-0.0019` |
| 29 | AtomicChat GSQ-RCO Q2_K-Fast | `gguf` | `282.8` | `2.749` | `86.88%` | `0.1063` | `0.1124` | `-0.0061` |
| 30 | OpenferenceLabs Q3_K_M | `gguf` | `323.6` | `3.808` | `85.88%` | `0.1250` | `0.1302` | `-0.0052` |
| 31 | Project Maya-S | `gguf` | `289.3` | `2.062` | `84.74%` | `0.1459` | `0.1524` | `-0.0065` |
| 32 | Xylolabs 256GB | `gguf` | `208.3` | `2.206` | `84.71%` | `0.1569` | `0.1531` | `+0.0037` |
| 33 | Unsloth UD-IQ1_M | `gguf` | `233.2` | `1.946` | `84.41%` | `0.1579` | `0.1591` | `-0.0012` |
| 34 | magnitudedev IQ2_XXS | `gguf` | `231.7` | `1.938` | `84.00%` | `0.1731` | `0.1677` | `+0.0054` |
| 35 | AtomicChat AD-IQ1_M | `gguf` | `243.5` | `2.087` | `82.77%` | `0.2004` | `0.1949` | `+0.0055` |
| 36 | AtomicChat GSQ-RCO IQ2_XXS | `gguf` | `231.9` | `1.944` | `82.04%` | `0.2121` | `0.2118` | `+0.0003` |
| 37 | **HTR-W1.1 1.65 (lm4 Engram)** | `htr` | `213.9` | `1.645` | `81.82%` | `0.1568*` | `0.2170` | `-0.0602` |
| 38 | SAGE REXL3 1.55bpw (1x Spark) | `exl3` | `298.3` | `1.544` | `81.74%` | `0.2225` | `0.2191` | `+0.0033` |
| 39 | Unsloth UD-IQ1_S | `gguf` | `217.0` | `1.696` | `81.50%` | `0.2276` | `0.2249` | `+0.0027` |
| 40 | **HTR-W1.1 1.55 (lm4 Engram)** | `htr` | `208.0` | `1.552` | `81.11%` | `0.1704*` | `0.2345` | `-0.0641` |
| 41 | kaitchup dondon IQ1_S | `gguf` | `215.9` | `1.650` | `80.23%` | `0.2686` | `0.2571` | `+0.0115` |
| 42 | Project Maya-XS | `gguf` | `259.0` | `1.613` | `79.44%` | `0.2740` | `0.2783` | `-0.0043` |
| 43 | AtomicChat GSQ-RCO IQ1_M | `gguf` | `215.6` | `1.686` | `79.41%` | `0.2806` | `0.2791` | `+0.0015` |
| 44 | Mia-AiLab EXL3 One-DGX-Spark (1.55bpw) | `exl3` | `297.3` | `1.550` | `79.16%` | `0.2879` | `0.2859` | `+0.0020` |
| 45 | OpenferenceLabs Q2_K | `gguf` | `246.5` | `2.896` | `70.76%` | `0.5671` | `0.5655` | `+0.0016` |

</details>

### Ultra-Low-Bit Tier (`≤ 1.75` Routed bpw — All 8 Models)

| Rank | Model | Format | Disk (GiB) | Routed bpw | Top-1 ↑ |
|---:|---|---|---:|---:|---:|
| 1 | **HTR-W1.1 1.65 (lm4 Engram)** | `htr` | `213.9` | `1.645` | `81.82%` |
| 2 | SAGE REXL3 1.55bpw (1x Spark) | `exl3` | `298.3` | `1.544` | `81.74%` |
| 3 | Unsloth UD-IQ1_S | `gguf` | `217.0` | `1.696` | `81.50%` |
| 4 | **HTR-W1.1 1.55 (lm4 Engram)** | `htr` | `208.0` | `1.552` | `81.11%` |
| 5 | kaitchup dondon IQ1_S | `gguf` | `215.9` | `1.650` | `80.23%` |
| 6 | Project Maya-XS | `gguf` | `259.0` | `1.613` | `79.44%` |
| 7 | AtomicChat GSQ-RCO IQ1_M | `gguf` | `215.6` | `1.686` | `79.41%` |
| 8 | Mia-AiLab EXL3 One-DGX-Spark (1.55bpw) | `exl3` | `297.3` | `1.550` | `79.16%` |

### Full 45-Model Leaderboard (Raw Data: [`data/quantmark_ds41_comparison.json`](data/quantmark_ds41_comparison.json))

| Rank | Model | Format | Disk (GiB) | Routed bpw | Top-1 ↑ | Mean KL ↓ | KL Mode |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `472.0` | `4.250` | `94.63%` | `0.0192` | exact |
| 2 | [Xylolabs MXFP4_MOE](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.2` | `4.250` | `94.63%` | `0.0204` | exact |
| 3 | [AtomicChat AD-MXFP4](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `403.3` | `4.250` | `94.63%` | `0.0203` | exact |
| 4 | [mxxm-t MXFP4-E8](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `473.1` | `4.250` | `94.63%` | `0.0198` | exact |
| 5 | [mxxm-t MXFP4](https://huggingface.co/mxxm-t/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `375.8` | `4.250` | `94.35%` | `0.0228` | exact |
| 6 | [DeepSeek-V4.1-Flash EXLR8 (k4)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `451.4` | `4.000` | `93.85%` | `0.0245` | exact |
| 7 | [Unsloth UD-Q3_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `457.5` | `3.997` | `93.75%` | `0.0246` | exact |
| 8 | [Unsloth UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `394.5` | `3.729` | `93.14%` | `0.0296` | exact |
| 9 | [AtomicChat AD-Q3_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `349.5` | `3.763` | `92.78%` | `0.0347` | exact |
| 10 | [DeepSeek-V4.1-Flash EXLR8 (k3)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `388.2` | `3.000` | `92.31%` | `0.0386` | exact |
| 11 | [DeepSeek-V4.1-Flash EXLR8 (2.93 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `383.4` | `2.925` | `91.88%` | `0.0417` | exact |
| 12 | [**HTR-W1.1 3.125 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW) | `htr` | `307.6` | `3.125` | `91.84%` | `0.0304*` | top-20 LB* |
| 13 | [OpenferenceLabs Q4_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `414.3` | `4.844` | `91.64%` | `0.0445` | exact |
| 14 | [DeepSeek-V4.1-Flash EXLR8 (2.85 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `378.4` | `2.846` | `91.54%` | `0.0441` | exact |
| 15 | [SAGE REXL3 2.84bpw (2x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw) | `exl3` | `383.1` | `2.840` | `91.46%` | `0.0470` | exact |
| 16 | [Mia-AiLab EXL3 v3 (2.92bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | `exl3` | `387.1` | `2.900` | `90.92%` | `0.0516` | exact |
| 17 | [DeepSeek-V4.1-Flash EXLR8 (k2p5)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `356.5` | `2.500` | `90.62%` | `0.0569` | exact |
| 18 | [micachi EXL3 2.8bpw](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | `exl3` | `378.6` | `2.772` | `90.51%` | `0.0565` | exact |
| 19 | [DeepSeek-V4.1-Flash EXLR8 (2.55 bpw)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `359.4` | `2.546` | `90.34%` | `0.0563` | exact |
| 20 | [magnitudedev IQ3_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.5` | `3.062` | `90.21%` | `0.0621` | exact |
| 21 | [Unsloth UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `311.8` | `2.813` | `89.63%` | `0.0677` | exact |
| 22 | [Mia-AiLab EXL3 2xRTX-PRO-6000 (2.53bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000) | `exl3` | `360.1` | `2.500` | `89.21%` | `0.0738` | exact |
| 23 | [AtomicChat AD-Q2_K](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `303.3` | `3.031` | `88.86%` | `0.0797` | exact |
| 24 | [AtomicChat AD-IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `286.2` | `2.763` | `88.15%` | `0.0913` | exact |
| 25 | [DeepSeek-V4.1-Flash EXLR8 (k2)](https://huggingface.co/kindlingai/deepseek-v4.1-flash-1214-exlr8) | `exlr8` | `324.9` | `2.000` | `87.37%` | `0.0982` | exact |
| 26 | [Project Maya-M](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `310.4` | `2.396` | `87.35%` | `0.1023` | exact |
| 27 | [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `279.8` | `2.309` | `87.08%` | `0.1057` | exact |
| 28 | [AtomicChat GSQ-RCO IQ2_XS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `272.1` | `2.579` | `86.90%` | `0.1100` | exact |
| 29 | [AtomicChat GSQ-RCO Q2_K-Fast](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `282.8` | `2.749` | `86.88%` | `0.1063` | exact |
| 30 | [OpenferenceLabs Q3_K_M](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `323.6` | `3.808` | `85.88%` | `0.1250` | exact |
| 31 | [Project Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `289.3` | `2.062` | `84.74%` | `0.1459` | exact |
| 32 | [Xylolabs 256GB](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `208.3` | `2.206` | `84.71%` | `0.1569` | exact |
| 33 | [Unsloth UD-IQ1_M](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `233.2` | `1.946` | `84.41%` | `0.1579` | exact |
| 34 | [magnitudedev IQ2_XXS](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `231.7` | `1.938` | `84.00%` | `0.1731` | exact |
| 35 | [AtomicChat AD-IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `243.5` | `2.087` | `82.77%` | `0.2004` | exact |
| 36 | [AtomicChat GSQ-RCO IQ2_XXS](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `231.9` | `1.944` | `82.04%` | `0.2121` | exact |
| 37 | [**HTR-W1.1 1.65 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW) | `htr` | `213.9` | `1.645` | `81.82%` | `0.1568*` | top-20 LB* |
| 38 | [SAGE REXL3 1.55bpw (1x Spark)](https://huggingface.co/vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw) | `exl3` | `298.3` | `1.544` | `81.74%` | `0.2225` | exact |
| 39 | [Unsloth UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `217.0` | `1.696` | `81.50%` | `0.2276` | exact |
| 40 | [**HTR-W1.1 1.55 (lm4 Engram)**](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW) | `htr` | `208.0` | `1.552` | `81.11%` | `0.1704*` | top-20 LB* |
| 41 | [kaitchup dondon IQ1_S](https://huggingface.co/kaitchup/DeepSeek-V4.1-Flash-1214-dondon-GGUF) | `gguf` | `215.9` | `1.650` | `80.23%` | `0.2686` | exact |
| 42 | [Project Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) | `gguf` | `259.0` | `1.613` | `79.44%` | `0.2740` | exact |
| 43 | [AtomicChat GSQ-RCO IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `gguf` | `215.6` | `1.686` | `79.41%` | `0.2806` | exact |
| 44 | [Mia-AiLab EXL3 One-DGX-Spark (1.55bpw)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) | `exl3` | `297.3` | `1.550` | `79.16%` | `0.2879` | exact |
| 45 | [OpenferenceLabs Q2_K](https://huggingface.co/OpenferenceLabs/DeepSeek-V4.1-Flash-1214-GGUF) | `gguf` | `246.5` | `2.896` | `70.76%` | `0.5671` | exact |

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
