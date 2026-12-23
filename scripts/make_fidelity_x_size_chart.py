#!/usr/bin/env python3
"""Generate QuantMark Fidelity % x Disk Size chart (12_quantmark_fidelity_x_size.png)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "quantmark_ds41_comparison.json"
OUT_PATH = ROOT / "charts" / "12_quantmark_fidelity_x_size.png"

BG_FIG = "#FFFFFF"
BG_AX = "#F8FAFC"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
BORDER = "#CBD5E1"

FMT_STYLE = {
    "htr":   {"color": "#0284C7", "marker": "*", "label": "HTR-W1.1 (lm4 Engram ~103 GiB)", "size": 270, "z": 12},
    "cvq":   {"color": "#DC2626", "marker": "^", "label": "Ciru CVQ v2.3† (vs Native RCS)", "size": 140, "z": 11},
    "exlr8": {"color": "#7C3AED", "marker": "D", "label": "EXLR8", "size": 62, "z": 5},
    "exl3":  {"color": "#EA580C", "marker": "s", "label": "EXL3 / SAGE-REXL3", "size": 62, "z": 5},
    "gguf":  {"color": "#64748B", "marker": "o", "label": "GGUF", "size": 46, "z": 4},
}

HTR_COLORS = {
    "htr-w11-3.125": "#0F766E",
    "htr-w11-1.65":  "#0284C7",
    "htr-w11-1.55":  "#2563EB",
}

SHORT_LABELS = {
    "htr-w11-3.125": "HTR-W1.1 3.125",
    "htr-w11-1.65": "HTR-W1.1 1.65",
    "htr-w11-1.55": "HTR-W1.1 1.55",
    "ciru-cvq-v23-2.58bpw": "Ciru CVQ v2.3†",
    "ds41-unsloth-ud-q2-k-xl": "Unsloth UD-Q2_K_XL",
    "ds41-unsloth-ud-iq1-s": "Unsloth UD-IQ1_S",
    "ds41-unsloth-ud-iq1-m": "Unsloth UD-IQ1_M",
    "ds41-unsloth-ud-iq3-s": "Unsloth UD-IQ3_S",
    "ds41-unsloth-ud-q4-k-xl": "Unsloth UD-Q4_K_XL",
    "ds41-unsloth-ud-q3-k-xl": "Unsloth UD-Q3_K_XL",
    "ds41-vcruz305-sage-rexl3-1.55bpw": "SAGE REXL3 1.55",
    "ds41-vcruz305-sage-rexl3-2.84bpw": "SAGE REXL3 2.84",
    "ds41-mia-ailab-one-dgx-spark": "Mia EXL3 1.55",
    "ds41-mia-ailab-2xrtx-pro-6000": "Mia EXL3 2.53",
    "ds41-kaitchup-dondon-iq1-s": "kaitchup IQ1_S",
    "ds41-atomicchat-gsq-rco-iq1-m": "GSQ-RCO IQ1_M",
    "ds41-atomicchat-ad-q2-k": "Atomic AD-Q2_K",
    "ds41-atomicchat-ad-q3-k": "Atomic AD-Q3_K",
    "ds41-atomicchat-ad-mxfp4": "Atomic AD-MXFP4",
    "ds41-magnitudedev-iq3-xxs": "magdev IQ3_XXS",
    "ds41-magnitudedev-iq2-xxs": "magdev IQ2_XXS",
    "ds41-maya-xs": "Project Maya-XS",
    "ds41-xylolabs-256gb": "Xylolabs 256GB",
    "ds41-mxxm-mxfp4": "mxxm-t MXFP4",
    "ds41-exlr8-k3": "EXLR8 k3",
    "ds41-exlr8-bit293": "EXLR8 2.93",
    "ds41-exlr8-bit285": "EXLR8 2.85",
    "ds41-exlr8-bit255": "EXLR8 2.55",
    "ds41-exlr8-k2p5": "EXLR8 k2p5",
    "ds41-exlr8-k2": "EXLR8 k2",
    "ds41-exlr8-k4": "EXLR8 k4",
    "ds41-openferencelabs-q2-k": "Openference Q2_K",
    "ds41-openferencelabs-q3-k-m": "Openference Q3_K_M",
    "ds41-openferencelabs-q4-k-m": "Openference Q4_K_M",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.facecolor": BG_AX,
    "figure.facecolor": BG_FIG,
    "savefig.facecolor": BG_FIG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def load_models():
    data = json.loads(DATA_PATH.read_text())
    ms = []
    for m in data["models"]:
        bd = m.get("by_domain") or {}
        if not bd or m.get("disk_size_gib") is None:
            continue
        mk = sum(v["kl_nats"] for v in bd.values()) / len(bd)
        fid = 100.0 * math.exp(-mk)
        mm = dict(m)
        mm["macro_all_kl"] = mk
        mm["fidelity_pct"] = fid
        mm["fid_per_gib"] = fid / mm["disk_size_gib"]
        ms.append(mm)
    return ms


def pareto_upper_left(points):
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    front = []
    best_y = -1.0
    for x, y, m in pts:
        if y > best_y:
            front.append((x, y, m))
            best_y = y
    return front


def main():
    models = load_models()
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(16.5, 9.6), dpi=180,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.34},
    )

    # Panel A: QuantMark Fidelity % vs Disk Size (GiB) with Tier S/A/B/C/D bands
    bands = [
        (97.0, 100.5, "#DCFCE7", "Tier S (≥97%)"),
        (95.0, 97.0,  "#E0F2FE", "Tier A (95–97%)"),
        (92.0, 95.0,  "#FEF9C3", "Tier B (92–95%)"),
        (88.0, 92.0,  "#FFEDD5", "Tier C (88–92%)"),
        (74.0, 88.0,  "#FEE2E2", "Tier D (<88%)"),
    ]
    for lo, hi, col, lbl in bands:
        axL.axhspan(lo, hi, color=col, alpha=0.45, zorder=0)
        axL.text(496, (lo + min(hi, 99.6)) / 2, lbl, fontsize=7.0, color=MUTED,
                 ha="right", va="center", alpha=0.9, zorder=1)
    axL.axhline(80.0, color="#DC2626", linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)
    axL.text(204, 80.35, "Sweet Spot ≥80%", fontsize=7.1, color="#B91C1C", ha="left", va="bottom", zorder=1)

    pts = [(m["disk_size_gib"], m["fidelity_pct"], m) for m in models]
    front = pareto_upper_left(pts)
    axL.plot([p[0] for p in front], [p[1] for p in front],
             linestyle="--", linewidth=1.5, color=TEXT, alpha=0.5, zorder=2,
             label="Pareto frontier (Disk vs Fidelity)")

    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [p for p in pts if p[2]["format"] == fmt]
        axL.scatter([p[0] for p in sub], [p[1] for p in sub],
                    s=st["size"], c=st["color"], marker=st["marker"],
                    edgecolors=TEXT if fmt == "cvq" else "#FFFFFF",
                    linewidths=0.9 if fmt == "cvq" else 0.55,
                    alpha=0.94 if fmt == "cvq" else 0.85, zorder=st["z"], label=st["label"])

    for x, y, m in [p for p in pts if p[2]["format"] == "htr"]:
        axL.scatter([x], [y], s=FMT_STYLE["htr"]["size"], c=HTR_COLORS[m["arm"]],
                    marker="*", edgecolors=TEXT, linewidths=0.75, zorder=12)

    ann = {
        "htr-w11-3.125": (-18, 12, "right", "bottom", True),
        "htr-w11-1.65":  (24, 14, "left", "bottom", True),
        "htr-w11-1.55":  (22, -44, "left", "top", True),
        "ciru-cvq-v23-2.58bpw": (-16, -24, "right", "top", True),
        "ds41-unsloth-ud-iq1-s": (26, -6, "left", "center", False),
        "ds41-magnitudedev-iq3-xxs": (-14, -22, "right", "top", False),
        "ds41-exlr8-bit293": (10, -16, "left", "top", False),
    }
    by_arm = {m["arm"]: m for m in models}
    for arm, (dx, dy, ha, va, bold) in ann.items():
        if arm not in by_arm:
            continue
        m = by_arm[arm]
        lbl = f"{SHORT_LABELS.get(arm, m['label'])}\n{m['fidelity_pct']:.2f}% @ {m['disk_size_gib']:.0f}G"
        col = HTR_COLORS.get(arm, FMT_STYLE[m["format"]]["color"]) if bold else TEXT
        axL.annotate(
            lbl, (m["disk_size_gib"], m["fidelity_pct"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.6 if bold else 6.8, fontweight="bold" if bold else "normal",
            color=col, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color=col if bold else MUTED, lw=0.8 if bold else 0.5),
            zorder=15,
        )

    axL.set_xlim(196, 502)
    axL.set_ylim(74.5, 100.3)
    axL.set_xlabel("Total Disk Size (GiB, incl. Engram)  —  smaller is better ←", fontsize=9.8, fontweight="bold", labelpad=6)
    axL.set_ylabel("QuantMark Fidelity % = 100 · exp(−macro_all_kl)  —  higher is better ↑", fontsize=9.8, fontweight="bold", labelpad=6)
    axL.set_title("A. QuantMark Fidelity % vs Disk Size (Tier S–D Bands)", fontsize=11.0, fontweight="bold", pad=8)
    axL.grid(True, color=GRID, linewidth=0.65, zorder=1)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label=FMT_STYLE["htr"]["label"],
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=12)
    hL, _ = axL.get_legend_handles_labels()
    axL.legend(handles=[htr_handle] + hL, loc="lower right", frameon=True,
               facecolor="#FFFFFF", edgecolor=BORDER, fontsize=7.5)

    # Panel B: All 46 models ranked by Fidelity % per GiB (efficiency ratio)
    ms_r = sorted(models, key=lambda m: -m["fid_per_gib"])
    y = np.arange(len(ms_r))
    cols = [
        HTR_COLORS[m["arm"]] if m["format"] == "htr" else FMT_STYLE[m["format"]]["color"]
        for m in ms_r
    ]
    vals = [m["fid_per_gib"] for m in ms_r]
    axR.barh(y, vals, height=0.76, color=cols, alpha=0.88, edgecolor="none", zorder=3)
    axR.set_yticks(y)
    ylabs = [
        f"{SHORT_LABELS.get(m['arm'], m['label'])}{'*' if m['format'] == 'htr' else ''}"
        for m in ms_r
    ]
    axR.set_yticklabels(ylabs, fontsize=6.8)
    for tick, m in zip(axR.get_yticklabels(), ms_r):
        if m["format"] == "htr":
            tick.set_fontweight("bold")
            tick.set_color(HTR_COLORS[m["arm"]])
        elif m["format"] == "cvq":
            tick.set_fontweight("bold")
            tick.set_color(FMT_STYLE["cvq"]["color"])

    max_v = max(vals)
    for i, m in enumerate(ms_r):
        axR.text(vals[i] + max_v * 0.012, i,
                 f"{m['fid_per_gib']:.3f}  ({m['fidelity_pct']:.1f}%)",
                 va="center", ha="left", fontsize=5.9,
                 fontweight="bold" if m["format"] in ("htr", "cvq") else "normal",
                 color=TEXT if m["format"] in ("htr", "cvq") else MUTED)

    axR.invert_yaxis()
    axR.set_xlim(0, max_v * 1.30)
    axR.set_xlabel("Fidelity % per GiB  (higher is better →)", fontsize=9.8, fontweight="bold", labelpad=6)
    axR.set_title("B. Fidelity × Size Efficiency Ranking (all 46 models)", fontsize=11.0, fontweight="bold", pad=8)
    axR.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)

    fig.suptitle(
        "QuantMark Fidelity × Size — DeepSeek-V4.1-Flash-1214 (46 Models incl. Ciru CVQ v2.3†)",
        fontsize=14.0, fontweight="bold", y=0.968,
    )
    fig.text(
        0.5, 0.012,
        "DeepSeek-V4.1-Flash-1214  |  Fidelity % = 100 · exp(−macro_all_kl), unweighted 10-domain mean  |  "
        "42 community + 3 HTR-W1.1* + 1 Ciru CVQ v2.3†  |  "
        "†Ciru CVQ v2.3 scored exact full-vocab FP64 vs Native FP8+MXFP4 on Ciru RCS (M5 Ultra; 369.4 GiB = 180.2 GiB CVQ + 189.1 GiB native Engram)",
        ha="center", va="bottom", fontsize=7.5, color=MUTED,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.895, bottom=0.095)
    fig.savefig(OUT_PATH, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
