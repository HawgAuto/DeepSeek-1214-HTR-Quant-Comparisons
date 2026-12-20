# DeepSeek-V4.1-Flash-1214 — HTR vs EXL3

Apples-to-apples **KLD4** benchmark comparing **HTR-W1.1** quantizations (`1.55v1`, `1.65`, `K3Plus`) against community **EXL3 / SAGE-REXL3** releases (`SAGE 1.55`, `Mia 1.55`, `tekosML 1.60`) on the official FP8/FP4 [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) teacher.

![DeepSeek-V4.1-Flash-1214 Full-Range Fidelity Map](charts/00_full_range_fidelity_map.png)

### Key Takeaways

- **HTR 1.55v1 (`1.552 bpw`)** cuts 6-domain overlap-free KL by **-27.5% vs SAGE**, **-35.5% vs Mia**, and **-44.3% vs tekosML** (`0.2055` vs `0.2836` / `0.3186` / `0.3690`).
- **Beats all three EXL3 releases on every single one of the 6 domains** across both Mean KL and Top-1 teacher agreement.
- **Stronger even with compressed Engram:** all three HTR builds were evaluated with **4-bit `lm4` Engram (~103 GiB)**, whereas all three community EXL3 builds were evaluated with lossless **raw FP8 Engram (~189 GiB)**.
- **Reference Hessians published:** dense (`41` files incl. `head.safetensors`) + surviving MoE (`24` files across layers `12, 19, 20, 21, 22, 28`) + routing stats are available at [hstolte/DeepSeek-V4.1-Flash-1214-MaCa-Hessians](https://huggingface.co/datasets/hstolte/DeepSeek-V4.1-Flash-1214-MaCa-Hessians).

## Models Evaluated

| Model | Routed bpw | Engram Evaluated | Hugging Face Repo | Raw Report |
|---|---:|---|---|---|
| **HTR K3Plus** | `3.125` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1-K3Plus`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1-K3Plus) | [`data/k3plus_kld4_report.json`](data/k3plus_kld4_report.json) |
| **HTR 1.65** | `1.645` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1-1.65bpw`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1-1.65bpw) | [`data/k165_kld4_report.json`](data/k165_kld4_report.json) |
| **HTR 1.55v1** | `1.552` | lm4 4-bit (~103 GiB) | [`hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1`](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-W1.1) | [`data/k155_v1_control_kld4_report.json`](data/k155_v1_control_kld4_report.json) |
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
```
