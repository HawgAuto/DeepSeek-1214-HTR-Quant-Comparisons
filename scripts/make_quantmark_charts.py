#!/usr/bin/env python3
"""Generate 4 publication-grade QuantMark comparison charts (46 DeepSeek-V4.1-Flash-1214 models)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "quantmark_ds41_comparison.json"
OUT_DIR = ROOT / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG_FIG = "#FFFFFF"
BG_AX = "#F8FAFC"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
BORDER = "#CBD5E1"

FMT_STYLE = {
    "htr":   {"color": "#0284C7", "marker": "*", "label": "HTR-W1.1 (lm4 Engram)", "size": 210, "z": 10},
    "cvq":   {"color": "#DC2626", "marker": "^", "label": "Ciru CVQ v2.3 (vs Native RCS†)", "size": 125, "z": 9},
    "exlr8": {"color": "#7C3AED", "marker": "D", "label": "EXLR8", "size": 68, "z": 5},
    "exl3":  {"color": "#EA580C", "marker": "s", "label": "EXL3 / SAGE-REXL3", "size": 68, "z": 5},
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
    "ds41-kaitchup-dondon-iq1-s": "kaitchup IQ1_S",
    "ds41-atomicchat-gsq-rco-iq1-m": "GSQ-RCO IQ1_M",
    "ds41-atomicchat-ad-q2-k": "Atomic AD-Q2_K",
    "ds41-atomicchat-ad-q3-k": "Atomic AD-Q3_K",
    "ds41-magnitudedev-iq3-xxs": "magdev IQ3_XXS",
    "ds41-magnitudedev-iq2-xxs": "magdev IQ2_XXS",
    "ds41-maya-xs": "Project Maya-XS",
    "ds41-xylolabs-256gb": "Xylolabs 256GB",
    "ds41-mxxm-mxfp4": "mxxm-t MXFP4",
    "ds41-exlr8-k3": "EXLR8 k3",
    "ds41-exlr8-bit293": "EXLR8 2.93",
    "ds41-exlr8-k2p5": "EXLR8 k2p5",
    "ds41-exlr8-k2": "EXLR8 k2",
    "ds41-exlr8-k4": "EXLR8 k4",
    "ds41-openferencelabs-q2-k": "Openference Q2_K",
    "ds41-openferencelabs-q3-k-m": "Openference Q3_K_M",
    "ds41-openferencelabs-q4-k-m": "Openference Q4_K_M",
}

DOMAIN_LABELS = {
    "agentic": "Agentic",
    "code": "Code",
    "multilingual": "Multilingual",
    "prose": "Prose",
    "realmark_sessions": "RealMark\nSessions",
    "reasoning": "Reasoning",
    "canary_legal": "Canary:\nLegal",
    "canary_literary": "Canary:\nLiterary",
    "canary_scientific": "Canary:\nScientific",
    "canary_syslogs": "Canary:\nSyslogs",
}

FOOTER_TOP1 = (
    "DeepSeek-V4.1-Flash-1214  |  QuantMark Public Pack (70 rows, 71,874 scored tokens)  |  "
    "42 community receipts + 3 HTR-W1.1 builds + 1 Ciru CVQ v2.3†  |  "
    "†Ciru CVQ v2.3 scored vs Native FP8+MXFP4 on Ciru RCS (M5 Ultra), exact full-vocab FP64"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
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
    return data["models"]


def pareto_frontier(points, maximize_y=True):
    """Given (x, y, item), return non-dominated frontier minimizing x and maximizing y."""
    pts = sorted(points, key=lambda p: (p[0], -p[1] if maximize_y else p[1]))
    frontier = []
    best_y = -1e18 if maximize_y else 1e18
    for p in pts:
        if (maximize_y and p[1] > best_y) or (not maximize_y and p[1] < best_y):
            frontier.append(p)
            best_y = p[1]
    return frontier


def add_footer(fig, text=FOOTER_TOP1, y=0.012):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.8, color=MUTED)


def chart_05_leaderboard(models):
    ms = sorted(models, key=lambda m: m["top1_match_rate"])
    n = len(ms)
    fig, ax = plt.subplots(figsize=(13.5, 13.8), dpi=180)
    y = np.arange(n)

    for i, m in enumerate(ms):
        is_htr = m["format"] == "htr"
        c = HTR_COLORS[m["arm"]] if is_htr else FMT_STYLE[m["format"]]["color"]
        alpha = 1.0 if is_htr else 0.78
        t1 = 100.0 * m["top1_match_rate"]
        bh = 0.74 if is_htr else 0.62
        ax.barh(i, t1, height=bh, color=c, alpha=alpha,
                edgecolor=TEXT if is_htr else "none", linewidth=1.1 if is_htr else 0.0, zorder=3)
        if is_htr:
            ax.axhspan(i - 0.48, i + 0.48, color=c, alpha=0.09, zorder=1)
        dg = f"{m['disk_size_gib']:.1f} GiB" if m["disk_size_gib"] else "-"
        rb = f"{m['routed_bpw']:.2f} bpw" if m["routed_bpw"] else "-"
        txt = f"{t1:.2f}%   ({dg} | {rb})"
        ax.text(t1 + 0.25, i, txt, va="center", ha="left",
                fontsize=7.3 if is_htr else 6.6,
                fontweight="bold" if is_htr else "normal",
                color=TEXT if is_htr else MUTED)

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

    ax.set_xlim(68, 102.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Exact Top-1 Teacher Agreement (%)  —  higher is better →", fontsize=10, fontweight="bold", labelpad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        mpatches.Patch(color="#0F766E", label="HTR-W1.1 3.125 (#12 overall)"),
        mpatches.Patch(color="#0284C7", label="HTR-W1.1 1.65 (#37, #1 ≤1.75 bpw)"),
        mpatches.Patch(color="#2563EB", label="HTR-W1.1 1.55 (#40, smallest disk)"),
        mpatches.Patch(color=FMT_STYLE["cvq"]["color"], alpha=0.88, label="Ciru CVQ v2.3† (vs Native RCS)"),
        mpatches.Patch(color=FMT_STYLE["exlr8"]["color"], alpha=0.78, label="EXLR8"),
        mpatches.Patch(color=FMT_STYLE["exl3"]["color"], alpha=0.78, label="EXL3 / SAGE-REXL3"),
        mpatches.Patch(color=FMT_STYLE["gguf"]["color"], alpha=0.78, label="GGUF"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF",
              edgecolor=BORDER, fontsize=8.0, ncol=2)

    fig.suptitle("QuantMark Full Leaderboard — DeepSeek-V4.1-Flash-1214 (46 Models)",
                 fontsize=14.5, fontweight="bold", y=0.978)
    ax.set_title("Exact Top-1 match rate on the 70-row public teacher pack (71,874 tokens) — sorted best to worst",
                 fontsize=9.8, color=MUTED, pad=10)
    add_footer(fig, y=0.008)
    fig.subplots_adjust(left=0.255, right=0.975, top=0.935, bottom=0.055)
    out = OUT_DIR / "05_quantmark_full_leaderboard_top1.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_05b_fidelity_leaderboard(models):
    import math
    for m in models:
        bd = m["by_domain"]
        mk = sum(v["kl_nats"] for v in bd.values()) / len(bd)
        m["_macro_kl"] = mk
        m["_fid"] = 100.0 * math.exp(-mk)
        m["_tier"] = (
            "S" if m["_fid"] >= 97.0 else
            "A" if m["_fid"] >= 95.0 else
            "B" if m["_fid"] >= 92.0 else
            "C" if m["_fid"] >= 88.0 else "D"
        )

    ms = sorted(models, key=lambda m: m["_fid"])
    n = len(ms)
    fig, ax = plt.subplots(figsize=(13.5, 13.8), dpi=180)
    y = np.arange(n)

    # Subtle Tier vertical reference bands
    for x0, x1, col, lbl in [
        (55.0, 88.0, "#F8FAFC", "D"),
        (88.0, 92.0, "#FFFBEB", "C"),
        (92.0, 95.0, "#EFF6FF", "B"),
        (95.0, 97.0, "#ECFEFF", "A"),
        (97.0, 100.0, "#ECFDF5", "S"),
    ]:
        ax.axvspan(x0, x1, color=col, alpha=0.55, zorder=0)
        ax.text((x0 + x1) / 2.0, n - 0.15, f"Tier {lbl}", ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=MUTED, clip_on=False)

    for xv in [88.0, 92.0, 95.0, 97.0]:
        ax.axvline(xv, color="#CBD5E1", linewidth=0.8, linestyle="--", zorder=1)

    for i, m in enumerate(ms):
        is_htr = m["format"] == "htr"
        c = HTR_COLORS[m["arm"]] if is_htr else FMT_STYLE[m["format"]]["color"]
        alpha = 1.0 if is_htr else 0.78
        fid = m["_fid"]
        bh = 0.74 if is_htr else 0.62
        ax.barh(i, fid, height=bh, color=c, alpha=alpha,
                edgecolor=TEXT if is_htr else "none", linewidth=1.1 if is_htr else 0.0, zorder=3)
        if is_htr:
            ax.axhspan(i - 0.48, i + 0.48, color=c, alpha=0.09, zorder=2)
        dg = f"{m['disk_size_gib']:.1f} GiB" if m["disk_size_gib"] else "-"
        rb = f"{m['routed_bpw']:.2f} bpw" if m["routed_bpw"] else "-"
        txt = f"{fid:.2f}% [{m['_tier']}]   ({dg} | {rb})"
        ax.text(fid + 0.22, i, txt, va="center", ha="left",
                fontsize=7.3 if is_htr else 6.6,
                fontweight="bold" if is_htr else "normal",
                color=TEXT if is_htr else MUTED)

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

    ax.set_xlim(55, 110.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("QuantMark Fidelity %  =  100 × exp(−macro_all_kl)  —  higher is better →", fontsize=10, fontweight="bold", labelpad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Dynamic ranks for legend
    rk_map = {m["arm"]: n - i for i, m in enumerate(ms)}
    handles = [
        mpatches.Patch(color="#0F766E", label=f"HTR-W1.1 3.125 (#{rk_map['htr-w11-3.125']} overall, Tier A)"),
        mpatches.Patch(color="#0284C7", label=f"HTR-W1.1 1.65 (#{rk_map['htr-w11-1.65']}, Tier D)"),
        mpatches.Patch(color="#2563EB", label=f"HTR-W1.1 1.55 (#{rk_map['htr-w11-1.55']}, smallest disk)"),
        mpatches.Patch(color=FMT_STYLE["cvq"]["color"], alpha=0.88, label=f"Ciru CVQ v2.3† (#{rk_map['ciru-cvq-v23-2.58bpw']}, vs Native RCS)"),
        mpatches.Patch(color=FMT_STYLE["exlr8"]["color"], alpha=0.78, label="EXLR8"),
        mpatches.Patch(color=FMT_STYLE["exl3"]["color"], alpha=0.78, label="EXL3 / SAGE-REXL3"),
        mpatches.Patch(color=FMT_STYLE["gguf"]["color"], alpha=0.78, label="GGUF"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF",
              edgecolor=BORDER, fontsize=8.0, ncol=2)

    fig.suptitle("QuantMark Full Fidelity Leaderboard — DeepSeek-V4.1-Flash-1214 (46 Models)",
                 fontsize=14.5, fontweight="bold", y=0.978)
    ax.set_title("Official Fidelity % = 100 × exp(−macro_all_kl) across 10 domains (71,874 tokens) — sorted best to worst",
                 fontsize=9.8, color=MUTED, pad=18)
    fig.text(0.5, 0.008, FOOTER_TOP1, ha="center", va="bottom", fontsize=6.6, color=MUTED)
    fig.subplots_adjust(left=0.255, right=0.975, top=0.935, bottom=0.055)
    out = OUT_DIR / "05b_quantmark_full_leaderboard_fidelity.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_06_disk_pareto(models):
    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=180)

    pts = [(m["disk_size_gib"], 100.0 * m["top1_match_rate"], m) for m in models if m["disk_size_gib"] is not None]
    front = pareto_frontier(pts, maximize_y=True)
    ax.plot([p[0] for p in front], [p[1] for p in front],
            linestyle="--", linewidth=1.6, color="#0F172A", alpha=0.45, zorder=2, label="Pareto frontier (disk vs Top-1)")

    # Plot non-HTR first
    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [p for p in pts if p[2]["format"] == fmt]
        ax.scatter([p[0] for p in sub], [p[1] for p in sub],
                   s=st["size"], marker=st["marker"], color=st["color"],
                   alpha=0.82, edgecolors="#FFFFFF", linewidths=0.7, zorder=st["z"], label=st["label"])

    # Plot HTR prominently
    for p in pts:
        m = p[2]
        if m["format"] == "htr":
            c = HTR_COLORS[m["arm"]]
            ax.scatter([p[0]], [p[1]], s=290, marker="*", color=c,
                       edgecolors=TEXT, linewidths=1.0, zorder=12)

    # Careful non-overlapping callouts
    ann = {
        "htr-w11-3.125": (-26, 22, "right", "bottom", True),
        "htr-w11-1.65":  (28, -2, "left", "center", True),
        "htr-w11-1.55":  (18, -38, "left", "top", True),
        "ciru-cvq-v23-2.58bpw": (-18, -28, "right", "top", True),
        "ds41-unsloth-ud-q2-k-xl": (16, -18, "left", "top", False),
        "ds41-unsloth-ud-iq1-s": (10, 22, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-1.55bpw": (10, 14, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-2.84bpw": (10, -14, "left", "top", False),
        "ds41-mia-ailab-one-dgx-spark": (10, -16, "left", "top", False),
        "ds41-exlr8-k3": (10, 10, "left", "bottom", False),
        "ds41-exlr8-k4": (-10, 10, "right", "bottom", False),
        "ds41-mxxm-mxfp4": (-6, -18, "right", "top", False),
        "ds41-unsloth-ud-q4-k-xl": (-10, -16, "right", "top", False),
        "ds41-atomicchat-ad-q3-k": (6, 16, "left", "bottom", False),
        "ds41-magnitudedev-iq3-xxs": (-16, -2, "right", "center", False),
        "ds41-xylolabs-256gb": (8, 12, "left", "bottom", False),
        "ds41-unsloth-ud-iq1-m": (8, 10, "left", "bottom", False),
        "ds41-openferencelabs-q2-k": (10, 0, "left", "center", False),
        "ds41-openferencelabs-q3-k-m": (10, -4, "left", "center", False),
    }
    for x, y, m in pts:
        arm = m["arm"]
        if arm not in ann:
            continue
        dx, dy, ha, va, bold = ann[arm]
        lbl = SHORT_LABELS.get(arm, m["label"])
        if bold:
            lbl = f"{lbl}\n{x:.1f} GiB · {y:.2f}%"
            c = HTR_COLORS.get(arm, FMT_STYLE[m["format"]]["color"])
            box = dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=c, lw=1.3, alpha=0.96)
        else:
            lbl = f"{lbl}"
            c = TEXT
            box = None
        ax.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=7.6 if bold else 6.8,
            fontweight="bold" if bold else "normal", color=c, bbox=box,
            arrowprops=dict(arrowstyle="-", color=c if bold else MUTED, lw=1.0 if bold else 0.6, alpha=0.8),
            zorder=15 if bold else 8,
        )

    ax.set_xlim(196, 488)
    ax.set_ylim(69.5, 96.8)
    ax.set_xlabel("Total Disk Footprint (GiB, incl. Engram)  —  smaller is better ←", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Exact Top-1 Teacher Agreement (%)  —  higher is better ↑", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.grid(color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label="HTR-W1.1 (lm4 Engram ~103 GiB)",
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=13)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=[htr_handle] + handles, loc="lower right", frameon=True,
              facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.4)

    fig.suptitle("Storage Efficiency Frontier — Total Disk Footprint vs Top-1 Accuracy",
                 fontsize=14.2, fontweight="bold", y=0.965)
    ax.set_title("4-bit lm4 Engram (~103 GiB) puts all three HTR-W1.1 builds on or near the Pareto frontier of all 46 QuantMark models",
                 fontsize=9.6, color=MUTED, pad=10)
    add_footer(fig)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.885, bottom=0.115)
    out = OUT_DIR / "06_quantmark_disk_size_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_07_routed_bpw_frontier(models):
    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=180)
    pts = [(m["routed_bpw"], 100.0 * m["top1_match_rate"], m) for m in models if m["routed_bpw"] is not None]
    front = pareto_frontier(pts, maximize_y=True)
    ax.plot([p[0] for p in front], [p[1] for p in front],
            linestyle="--", linewidth=1.6, color="#0F172A", alpha=0.45, zorder=2, label="Pareto frontier (routed bpw vs Top-1)")

    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [p for p in pts if p[2]["format"] == fmt]
        ax.scatter([p[0] for p in sub], [p[1] for p in sub],
                   s=st["size"], marker=st["marker"], color=st["color"],
                   alpha=0.82, edgecolors="#FFFFFF", linewidths=0.7, zorder=st["z"], label=st["label"])

    for p in pts:
        m = p[2]
        if m["format"] == "htr":
            c = HTR_COLORS[m["arm"]]
            ax.scatter([p[0]], [p[1]], s=290, marker="*", color=c,
                       edgecolors=TEXT, linewidths=1.0, zorder=12)

    ann = {
        "htr-w11-3.125": (14, -22, "left", "top", True),
        "ds41-unsloth-ud-q2-k-xl": (-14, -18, "right", "top", False),
        "ds41-exlr8-k3": (-10, 12, "right", "bottom", False),
        "ds41-exlr8-k4": (-10, 12, "right", "bottom", False),
        "ds41-atomicchat-ad-q3-k": (-12, 8, "right", "bottom", False),
        "ds41-unsloth-ud-q4-k-xl": (8, 8, "left", "bottom", False),
        "ds41-openferencelabs-q2-k": (-10, 0, "right", "center", False),
        "ds41-openferencelabs-q3-k-m": (10, -4, "left", "center", False),
        "ds41-openferencelabs-q4-k-m": (-12, -12, "right", "top", False),
    }
    for x, y, m in pts:
        arm = m["arm"]
        if arm not in ann:
            continue
        dx, dy, ha, va, bold = ann[arm]
        lbl = SHORT_LABELS.get(arm, m["label"])
        c = HTR_COLORS[arm] if bold else TEXT
        box = dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=c, lw=1.3, alpha=0.96) if bold else None
        if bold:
            lbl = f"{lbl}\n{x:.3f} bpw · {y:.2f}%"
        ax.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=7.6 if bold else 6.8,
                    fontweight="bold" if bold else "normal", color=c, bbox=box,
                    arrowprops=dict(arrowstyle="-", color=c if bold else MUTED, lw=1.0 if bold else 0.6),
                    zorder=15 if bold else 8)

    # Inset zoom on <= 1.75 routed bpw (the 8 ultra-low-bit models)
    axins = ax.inset_axes([0.46, 0.08, 0.50, 0.44])
    axins.set_facecolor("#FFFFFF")
    for p in pts:
        x, y, m = p
        if x <= 1.75:
            if m["format"] == "htr":
                c = HTR_COLORS[m["arm"]]
                axins.scatter([x], [y], s=210, marker="*", color=c, edgecolors=TEXT, linewidths=0.9, zorder=12)
            else:
                st = FMT_STYLE[m["format"]]
                axins.scatter([x], [y], s=58, marker=st["marker"], color=st["color"],
                              edgecolors="#FFFFFF", linewidths=0.7, zorder=8)

    zann = {
        "htr-w11-1.65": (8, 5, "left", "bottom", True),
        "htr-w11-1.55": (7, -6, "left", "top", True),
        "ds41-vcruz305-sage-rexl3-1.55bpw": (7, 3, "left", "bottom", False),
        "ds41-unsloth-ud-iq1-s": (0, -9, "center", "top", False),
        "ds41-kaitchup-dondon-iq1-s": (-7, 3, "right", "bottom", False),
        "ds41-maya-xs": (-7, 2, "right", "center", False),
        "ds41-atomicchat-gsq-rco-iq1-m": (0, -8, "center", "top", False),
        "ds41-mia-ailab-one-dgx-spark": (7, -3, "left", "top", False),
    }
    for x, y, m in pts:
        arm = m["arm"]
        if arm in zann:
            dx, dy, ha, va, bold = zann[arm]
            lbl = SHORT_LABELS.get(arm, m["label"])
            c = HTR_COLORS.get(arm, FMT_STYLE[m["format"]]["color"]) if bold else TEXT
            axins.annotate(lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                           ha=ha, va=va, fontsize=6.9 if bold else 6.4,
                           fontweight="bold" if bold else "normal", color=c,
                           arrowprops=dict(arrowstyle="-", color=c if bold else MUTED, lw=0.7 if bold else 0.45),
                           zorder=15)

    axins.set_xlim(1.52, 1.745)
    axins.set_ylim(78.3, 82.9)
    axins.set_title("Zoom: All 8 Models ≤ 1.75 Routed bpw  (HTR 1.65 = #1)", fontsize=8.0, fontweight="bold", pad=4, color="#0284C7")
    axins.grid(color=GRID, linewidth=0.55)
    axins.tick_params(labelsize=6.8)
    for sp in axins.spines.values():
        sp.set_edgecolor("#0284C7")
        sp.set_linewidth(1.1)

    # Highlight box on main axes
    rect = mpatches.Rectangle((1.51, 78.3), 0.235, 4.6, fill=True, facecolor="#0284C7",
                              alpha=0.06, edgecolor="#0284C7", linewidth=1.1, linestyle=":", zorder=1)
    ax.add_patch(rect)

    ax.set_xlim(1.42, 5.00)
    ax.set_ylim(69.5, 96.5)
    ax.set_xlabel("Routed MoE Bits per Weight (routed_bpw)  —  lower is smaller ←", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Exact Top-1 Teacher Agreement (%)  —  higher is better ↑", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.grid(color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label="HTR-W1.1 (lm4 Engram)",
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=13)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=[htr_handle] + handles, loc="upper left", frameon=True,
              facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.2)

    fig.suptitle("Routed MoE Efficiency Frontier — Routed bpw vs Top-1 Accuracy (46 Models)",
                 fontsize=14.2, fontweight="bold", y=0.965)
    ax.set_title("HTR-W1.1 1.65 ranks #1 among all 8 models ≤ 1.75 routed bpw; HTR-W1.1 3.125 hits 91.84% (#12 overall)",
                 fontsize=9.6, color=MUTED, pad=10)
    add_footer(fig)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.885, bottom=0.115)
    out = OUT_DIR / "07_quantmark_routed_bpw_frontier.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_08_per_domain_heatmap(models):
    by_arm = {m["arm"]: m for m in models}
    domains = ["agentic", "code", "reasoning", "prose", "realmark_sessions", "multilingual",
               "canary_legal", "canary_literary", "canary_scientific", "canary_syslogs"]

    panels = [
        ("~300–383 GiB Tier (3.125 / Q2_K_XL / IQ3_XXS / EXLR8)", [
            ("htr-w11-3.125", "HTR-W1.1 3.125*  (307.6 GiB | 92.05%)"),
            ("ciru-cvq-v23-2.58bpw", "Ciru CVQ v2.3†  (369.4 GiB | 90.33%)"),
            ("ds41-exlr8-bit293", "EXLR8 2.93 bpw  (383.4 GiB | 91.88%)"),
            ("ds41-vcruz305-sage-rexl3-2.84bpw", "SAGE REXL3 2.84  (383.1 GiB | 91.46%)"),
            ("ds41-magnitudedev-iq3-xxs", "magdev IQ3_XXS  (303.5 GiB | 90.21%)"),
            ("ds41-unsloth-ud-q2-k-xl", "Unsloth UD-Q2_K_XL  (311.8 GiB | 89.63%)"),
            ("ds41-atomicchat-ad-q2-k", "AtomicChat AD-Q2_K  (303.3 GiB | 88.86%)"),
        ], 0.0, 0.14),
        ("≤ 1.75 Routed bpw Tier (Ultra-Low-Bit)", [
            ("htr-w11-1.65", "HTR-W1.1 1.65*  (213.9 GiB | 81.82%)"),
            ("htr-w11-1.55", "HTR-W1.1 1.55*  (208.0 GiB | 81.11%)"),
            ("ds41-vcruz305-sage-rexl3-1.55bpw", "SAGE REXL3 1.55  (298.3 GiB | 81.74%)"),
            ("ds41-unsloth-ud-iq1-s", "Unsloth UD-IQ1_S  (217.0 GiB | 81.50%)"),
            ("ds41-kaitchup-dondon-iq1-s", "kaitchup IQ1_S  (215.9 GiB | 80.23%)"),
            ("ds41-maya-xs", "Project Maya-XS  (259.0 GiB | 79.44%)"),
            ("ds41-atomicchat-gsq-rco-iq1-m", "GSQ-RCO IQ1_M  (215.6 GiB | 79.41%)"),
            ("ds41-mia-ailab-one-dgx-spark", "Mia EXL3 1.55  (297.3 GiB | 79.16%)"),
        ], 0.02, 0.45),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(13.6, 8.8), dpi=180,
                             gridspec_kw={"height_ratios": [7, 8], "hspace": 0.42})

    for ax, (title, rows, vmin, vmax) in zip(axes, panels):
        mat = np.array([[by_arm[a]["by_domain"][d]["kl_nats"] for d in domains] for a, _ in rows])
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu_r", vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(domains)))
        ax.set_xticklabels([DOMAIN_LABELS[d] for d in domains], fontsize=8.3)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels([lbl for _, lbl in rows], fontsize=8.3)
        for tick, (arm, _) in zip(ax.get_yticklabels(), rows):
            if arm.startswith("htr-"):
                tick.set_fontweight("bold")
                tick.set_color(HTR_COLORS[arm])

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                norm = (val - vmin) / (vmax - vmin)
                txt_col = "#FFFFFF" if norm < 0.42 else TEXT
                is_htr = rows[i][0].startswith("htr-")
                ax.text(j, i, f"{val:.3f}{'*' if is_htr else ''}",
                        ha="center", va="center", fontsize=7.6,
                        fontweight="bold" if is_htr else "normal", color=txt_col)

        cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025)
        cbar.set_label("KL (nats) ↓", fontsize=8.2)
        cbar.ax.tick_params(labelsize=7.5)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8, loc="left")

    fig.suptitle("Per-Domain QuantMark KL Heatmap — Tier-Matched Neighbors (10 Domains)",
                 fontsize=14.0, fontweight="bold", y=0.97)
    fig.text(
        0.5, 0.928,
        "All 46 models are exact full-vocab fp64 KL (†Ciru CVQ v2.3 scored vs Native RCS on M5 Ultra); "
        "community receipts are exact full-vocab fp64 KL. Top-1 % shown in row labels is exact apples-to-apples.",
        ha="center", va="center", fontsize=8.4, color="#B45309", fontweight="bold",
    )
    add_footer(fig, y=0.012)
    fig.subplots_adjust(left=0.25, right=0.95, top=0.875, bottom=0.09)
    out = OUT_DIR / "08_quantmark_per_domain_comparison.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    models = load_models()
    print(f"Loaded {len(models)} models from {DATA_PATH}")
    chart_05_leaderboard(models)
    chart_05b_fidelity_leaderboard(models)
    chart_06_disk_pareto(models)
    chart_07_routed_bpw_frontier(models)
    chart_08_per_domain_heatmap(models)


if __name__ == "__main__":
    main()
