#!/usr/bin/env python3
"""Generate standalone QuantMark Fidelity x Size charts:
- charts/05c_quantmark_full_leaderboard_fidelity_x_size.png  (2430x2484 px, matches chart 05)
- charts/12_quantmark_fidelity_x_size.png                    (big standalone scatter plot)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "quantmark_ds41_comparison.json"
OUT_BAR = ROOT / "charts" / "05c_quantmark_full_leaderboard_fidelity_x_size.png"
OUT_SCATTER = ROOT / "charts" / "12_quantmark_fidelity_x_size.png"

BG_FIG = "#FFFFFF"
BG_AX = "#F8FAFC"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
BORDER = "#CBD5E1"

FMT_STYLE = {
    "htr":   {"color": "#0284C7", "marker": "*", "label": "HTR-W1.1 (lm4 Engram ~103 GiB)", "size": 310, "z": 12},
    "cvq":   {"color": "#DC2626", "marker": "^", "label": "Ciru CVQ v2.3† (vs Native RCS)", "size": 165, "z": 11},
    "exlr8": {"color": "#7C3AED", "marker": "D", "label": "EXLR8", "size": 70, "z": 5},
    "exl3":  {"color": "#EA580C", "marker": "s", "label": "EXL3 / SAGE-REXL3", "size": 70, "z": 5},
    "gguf":  {"color": "#64748B", "marker": "o", "label": "GGUF", "size": 52, "z": 4},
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

FOOTER_TEXT = (
    "DeepSeek-V4.1-Flash-1214  |  Fidelity % = 100 · exp(−macro_all_kl), unweighted 10-domain mean  |  "
    "42 community + 3 HTR-W1.1* + 1 Ciru CVQ v2.3†  |  "
    "†Ciru CVQ v2.3 scored exact full-vocab FP64 vs Native FP8+MXFP4 on Ciru RCS (M5 Ultra; 369.4 GiB = 180.2 GiB CVQ + 189.1 GiB native Engram)"
)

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
        tier = (
            "S" if fid >= 97.0 else
            "A" if fid >= 95.0 else
            "B" if fid >= 92.0 else
            "C" if fid >= 88.0 else "D"
        )
        mm = dict(m)
        mm["macro_all_kl"] = mk
        mm["fidelity_pct"] = fid
        mm["tier"] = tier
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


def make_bar_chart(models):
    """Exact same figsize/dpi/layout as 05_quantmark_full_leaderboard_top1.png (2430x2484 px)."""
    ms = sorted(models, key=lambda m: m["fid_per_gib"])
    n = len(ms)
    fig, ax = plt.subplots(figsize=(13.5, 13.8), dpi=180)
    y = np.arange(n)

    for i, m in enumerate(ms):
        is_htr = m["format"] == "htr"
        is_cvq = m["format"] == "cvq"
        c = HTR_COLORS[m["arm"]] if is_htr else FMT_STYLE[m["format"]]["color"]
        alpha = 1.0 if is_htr else (0.90 if is_cvq else 0.78)
        val = m["fid_per_gib"]
        bh = 0.74 if is_htr else (0.68 if is_cvq else 0.62)
        ax.barh(
            i, val, height=bh, color=c, alpha=alpha,
            edgecolor=TEXT if (is_htr or is_cvq) else "none",
            linewidth=1.1 if is_htr else (0.8 if is_cvq else 0.0),
            zorder=3,
        )
        if is_htr:
            ax.axhspan(i - 0.48, i + 0.48, color=c, alpha=0.09, zorder=1)
        dg = f"{m['disk_size_gib']:.1f} GiB"
        txt = f"{val:.4f}   ({m['fidelity_pct']:.2f}% [{m['tier']}] | {dg})"
        ax.text(
            val + 0.004, i, txt, va="center", ha="left",
            fontsize=7.3 if (is_htr or is_cvq) else 6.6,
            fontweight="bold" if (is_htr or is_cvq) else "normal",
            color=TEXT if (is_htr or is_cvq) else MUTED,
        )

    ylabels = []
    for i, m in enumerate(ms):
        rk = n - i
        lbl = m["label"].replace("DeepSeek-V4.1-Flash ", "").replace(" (lm4 Engram)", "")
        if len(lbl) > 36:
            lbl = lbl[:34] + "..."
        ylabels.append(f"#{rk:<2}  {lbl}")

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=7.2)
    for tick, m in zip(ax.get_yticklabels(), ms):
        if m["format"] == "htr":
            tick.set_fontweight("bold")
            tick.set_color(HTR_COLORS[m["arm"]])
        elif m["format"] == "cvq":
            tick.set_fontweight("bold")
            tick.set_color(FMT_STYLE["cvq"]["color"])

    max_v = max(m["fid_per_gib"] for m in ms)
    ax.set_xlim(0, max_v * 1.36)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Fidelity % per GiB  =  [100 × exp(−macro_all_kl)] / Disk_GiB  —  higher is better →",
                  fontsize=10, fontweight="bold", labelpad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    rk_map = {m["arm"]: n - i for i, m in enumerate(ms)}
    handles = [
        mpatches.Patch(color="#2563EB", label=f"HTR-W1.1 1.55 (#{rk_map['htr-w11-1.55']} overall, smallest disk)"),
        mpatches.Patch(color="#0284C7", label=f"HTR-W1.1 1.65 (#{rk_map['htr-w11-1.65']} overall)"),
        mpatches.Patch(color="#0F766E", label=f"HTR-W1.1 3.125 (#{rk_map['htr-w11-3.125']} overall, Tier A)"),
        mpatches.Patch(color=FMT_STYLE["cvq"]["color"], alpha=0.90, label=f"Ciru CVQ v2.3† (#{rk_map['ciru-cvq-v23-2.58bpw']}, vs Native RCS)"),
        mpatches.Patch(color=FMT_STYLE["exlr8"]["color"], alpha=0.78, label="EXLR8"),
        mpatches.Patch(color=FMT_STYLE["exl3"]["color"], alpha=0.78, label="EXL3 / SAGE-REXL3"),
        mpatches.Patch(color=FMT_STYLE["gguf"]["color"], alpha=0.78, label="GGUF"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF",
              edgecolor=BORDER, fontsize=8.0, ncol=2)

    fig.suptitle("QuantMark Fidelity × Size Leaderboard — DeepSeek-V4.1-Flash-1214 (46 Models)",
                 fontsize=14.5, fontweight="bold", y=0.978)
    ax.set_title("Official Fidelity % per GiB of total disk footprint (incl. Engram, 71,874 tokens) — sorted best to worst",
                 fontsize=9.8, color=MUTED, pad=10)
    fig.text(0.5, 0.008, FOOTER_TEXT, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    fig.subplots_adjust(left=0.255, right=0.975, top=0.935, bottom=0.055)
    fig.savefig(OUT_BAR, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Wrote {OUT_BAR} ({OUT_BAR.stat().st_size:,} bytes)")


def make_scatter_chart(models):
    """Big standalone Fidelity % vs Disk Size scatter plot with Tier S-D bands & Pareto frontier."""
    fig, ax = plt.subplots(figsize=(13.4, 8.2), dpi=180)

    bands = [
        (97.0, 100.5, "#DCFCE7", "Tier S (≥97%)"),
        (95.0, 97.0,  "#E0F2FE", "Tier A (95–97%)"),
        (92.0, 95.0,  "#FEF9C3", "Tier B (92–95%)"),
        (88.0, 92.0,  "#FFEDD5", "Tier C (88–92%)"),
        (74.0, 88.0,  "#FEE2E2", "Tier D (<88%)"),
    ]
    for lo, hi, col, lbl in bands:
        ax.axhspan(lo, hi, color=col, alpha=0.45, zorder=0)
        ax.text(496, (lo + min(hi, 99.6)) / 2, lbl, fontsize=8.0, color=MUTED,
                ha="right", va="center", alpha=0.92, zorder=1)
    ax.axhline(80.0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.72, zorder=1)
    ax.text(496, 80.35, "Sweet Spot ≥80%", fontsize=8.0, color="#B91C1C", ha="right", va="bottom", zorder=1)

    pts = [(m["disk_size_gib"], m["fidelity_pct"], m) for m in models]
    front = pareto_upper_left(pts)
    ax.plot([p[0] for p in front], [p[1] for p in front],
            linestyle="--", linewidth=1.6, color=TEXT, alpha=0.5, zorder=2,
            label="Pareto frontier (Disk vs Fidelity)")

    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [p for p in pts if p[2]["format"] == fmt]
        ax.scatter([p[0] for p in sub], [p[1] for p in sub],
                   s=st["size"], c=st["color"], marker=st["marker"],
                   edgecolors=TEXT if fmt == "cvq" else "#FFFFFF",
                   linewidths=0.95 if fmt == "cvq" else 0.6,
                   alpha=0.94 if fmt == "cvq" else 0.85, zorder=st["z"], label=st["label"])

    for x, y, m in [p for p in pts if p[2]["format"] == "htr"]:
        ax.scatter([x], [y], s=FMT_STYLE["htr"]["size"], c=HTR_COLORS[m["arm"]],
                   marker="*", edgecolors=TEXT, linewidths=0.8, zorder=12)

    ann = {
        "htr-w11-3.125": (-20, 14, "right", "bottom", True),
        "htr-w11-1.65":  (28, 16, "left", "bottom", True),
        "htr-w11-1.55":  (24, -46, "left", "top", True),
        "ciru-cvq-v23-2.58bpw": (-18, -26, "right", "top", True),
        "ds41-unsloth-ud-iq1-s": (28, -4, "left", "center", False),
        "ds41-magnitudedev-iq3-xxs": (-16, -24, "right", "top", False),
        "ds41-exlr8-bit293": (12, -18, "left", "top", False),
    }
    by_arm = {m["arm"]: m for m in models}
    for arm, (dx, dy, ha, va, bold) in ann.items():
        if arm not in by_arm:
            continue
        m = by_arm[arm]
        lbl = f"{SHORT_LABELS.get(arm, m['label'])}\n{m['fidelity_pct']:.2f}% @ {m['disk_size_gib']:.0f}G"
        col = HTR_COLORS.get(arm, FMT_STYLE[m["format"]]["color"]) if bold else TEXT
        ax.annotate(
            lbl, (m["disk_size_gib"], m["fidelity_pct"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3 if bold else 7.4, fontweight="bold" if bold else "normal",
            color=col, ha=ha, va=va,
            arrowprops=dict(arrowstyle="-", color=col if bold else MUTED, lw=0.9 if bold else 0.55),
            zorder=15,
        )

    ax.set_xlim(196, 502)
    ax.set_ylim(74.5, 100.3)
    ax.set_xlabel("Total Disk Size (GiB, incl. Engram)  —  smaller is better ←", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("QuantMark Fidelity % = 100 · exp(−macro_all_kl)  —  higher is better ↑", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.grid(True, color=GRID, linewidth=0.7, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label=FMT_STYLE["htr"]["label"],
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=13)
    hL, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[htr_handle] + hL, loc="lower right", frameon=True,
              facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.3)

    fig.suptitle(
        "QuantMark Fidelity % vs Disk Size — DeepSeek-V4.1-Flash-1214 (46 Models incl. Ciru CVQ v2.3†)",
        fontsize=14.0, fontweight="bold", y=0.968,
    )
    ax.set_title(
        "Tier S–D bands with Pareto frontier (upper-left is best) — see 05c for the full 46-model Fidelity × Size ranking bar chart",
        fontsize=9.6, color=MUTED, pad=10,
    )
    fig.text(0.5, 0.012, FOOTER_TEXT, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.895, bottom=0.10)
    fig.savefig(OUT_SCATTER, dpi=180, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Wrote {OUT_SCATTER} ({OUT_SCATTER.stat().st_size:,} bytes)")


def main():
    models = load_models()
    make_bar_chart(models)
    make_scatter_chart(models)


if __name__ == "__main__":
    main()
