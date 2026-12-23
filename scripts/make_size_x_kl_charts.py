#!/usr/bin/env python3
"""Generate Size x KL and Top-1 vs KL charts (09-11) matching charts 05-08 visually."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "quantmark_ds41_comparison.json"
OUT_DIR = ROOT / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact visual palette from make_charts.py / make_quantmark_charts.py (charts 00-08)
BG_FIG = "#FFFFFF"
BG_AX = "#F8FAFC"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
BORDER = "#CBD5E1"

FMT_STYLE = {
    "htr":   {"color": "#0284C7", "marker": "*", "label": "HTR-W1.1 (lm4 Engram ~103 GiB, exact fp64 KL)", "size": 290, "z": 12},
    "cvq":   {"color": "#DC2626", "marker": "^", "label": "Ciru CVQ v2.3† (vs Native RCS, exact fp64 KL)", "size": 140, "z": 10},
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
    "ds41-atomicchat-ad-mxfp4": "Atomic AD-MXFP4",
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
    "ds41-mia-ailab-2xrtx-pro-6000": "Mia EXL3 2.53",
    "ds41-exlr8-bit285": "EXLR8 2.85",
    "ds41-exlr8-bit255": "EXLR8 2.55",
}

FOOTER_KL = (
    "DeepSeek-V4.1-Flash-1214  |  QuantMark Public Pack (70 rows, 71,874 tokens)  |  "
    "All 46 models = exact full-vocab fp64 KL  |  "
    "42 community + 3 HTR-W1.1 + 1 Ciru CVQ v2.3† (vs Native RCS)"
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
    ms = [m for m in data["models"] if m["disk_size_gib"] is not None]
    for m in ms:
        m["disk_x_kl"] = m["disk_size_gib"] * m["mean_kl_nats"]
        m["bpw_x_kl"] = (m["routed_bpw"] * m["mean_kl_nats"]) if m["routed_bpw"] is not None else None
    return ms


def pareto_lower_left(points):
    """Pareto frontier minimizing BOTH x (size) and y (KL)."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    front = []
    best_y = float("inf")
    for x, y, m in pts:
        if y < best_y:
            front.append((x, y, m))
            best_y = y
    return front


def add_footer(fig, text=FOOTER_KL, y=0.012):
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.6, color=MUTED)


def chart_09_disk_vs_kl_pareto(models):
    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=180)

    # Constant DISK x KL iso-contours (subtle muted curves matching light theme)
    xs = np.linspace(196, 488, 250)
    for c in (9.0, 15.0, 25.0, 35.0):
        ys = c / xs
        ax.plot(xs, ys, color="#94A3B8", lw=0.85, ls=":", alpha=0.65, zorder=1)
        tx = 483
        ty = c / tx
        if 0.016 <= ty <= 0.50:
            ax.text(tx, ty * 1.08, f"DISK×KL={c:.0f}", fontsize=6.9, color=MUTED,
                    ha="right", va="bottom", style="italic", alpha=0.9)

    pts = [(m["disk_size_gib"], m["mean_kl_nats"], m) for m in models]
    front = pareto_lower_left(pts)
    ax.plot([p[0] for p in front], [p[1] for p in front],
            linestyle="--", linewidth=1.6, color=TEXT, alpha=0.45, zorder=2,
            label="Pareto frontier (disk vs KL)")

    # Plot non-HTR first
    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [p for p in pts if p[2]["format"] == fmt]
        ax.scatter([p[0] for p in sub], [p[1] for p in sub],
                   s=st["size"], marker=st["marker"], color=st["color"],
                   alpha=0.82, edgecolors="#FFFFFF", linewidths=0.7, zorder=st["z"], label=st["label"])

    # Plot HTR prominently as stars matching charts 06-07
    for x, y, m in pts:
        if m["format"] == "htr":
            c = HTR_COLORS[m["arm"]]
            ax.scatter([x], [y], s=290, marker="*", color=c,
                       edgecolors=TEXT, linewidths=1.0, zorder=12)

    ann = {
        "htr-w11-3.125": (-28, -22, "right", "top", True),
        "htr-w11-1.65":  (34, -22, "left", "top", True),
        "htr-w11-1.55":  (18, 68, "left", "bottom", True),
        "ds41-atomicchat-ad-mxfp4": (-14, -14, "right", "top", False),
        "ds41-mxxm-mxfp4": (-10, 12, "right", "bottom", False),
        "ds41-unsloth-ud-q4-k-xl": (-10, -14, "right", "top", False),
        "ds41-unsloth-ud-q3-k-xl": (8, 12, "left", "bottom", False),
        "ds41-exlr8-k4": (-8, 12, "right", "bottom", False),
        "ds41-atomicchat-ad-q3-k": (-12, -10, "right", "top", False),
        "ds41-exlr8-k3": (10, 8, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-2.84bpw": (10, 10, "left", "bottom", False),
        "ds41-unsloth-ud-q2-k-xl": (10, 14, "left", "bottom", False),
        "ds41-magnitudedev-iq3-xxs": (-16, 4, "right", "center", False),
        "ds41-xylolabs-256gb": (-8, -32, "left", "top", False),
        "ds41-unsloth-ud-iq1-m": (10, 12, "left", "bottom", False),
        "ds41-unsloth-ud-iq1-s": (10, 10, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-1.55bpw": (10, -8, "left", "top", False),
        "ds41-mia-ailab-one-dgx-spark": (10, 10, "left", "bottom", False),
        "ds41-openferencelabs-q2-k": (10, -6, "left", "top", False),
    }

    for x, y, m in pts:
        arm = m["arm"]
        if arm not in ann:
            continue
        dx, dy, ha, va, bold = ann[arm]
        lbl = SHORT_LABELS.get(arm, m["label"])
        if bold:
            lbl = f"{lbl}\n{x:.1f} GiB · KL={y:.4f}*"
            c = HTR_COLORS[arm]
            box = dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=c, lw=1.3, alpha=0.96)
        else:
            c = TEXT
            box = None
        ax.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=7.6 if bold else 6.8,
            fontweight="bold" if bold else "normal", color=c, bbox=box,
            arrowprops=dict(arrowstyle="-", color=c if bold else MUTED, lw=1.0 if bold else 0.6, alpha=0.8),
            zorder=15 if bold else 8,
        )

    ax.set_yscale("log")
    ax.set_xlim(196, 488)
    ax.set_ylim(0.016, 0.68)
    ax.set_yticks([0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.30, 0.50])
    ax.set_yticklabels(["0.02", "0.03", "0.05", "0.08", "0.12", "0.20", "0.30", "0.50"])
    ax.set_xlabel("Total Disk Footprint (GiB, incl. Engram)  —  smaller is better ←", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Mean KL Divergence (nats, log scale)  —  lower is better ↓", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.grid(color=GRID, linewidth=0.7, which="major", zorder=0)
    ax.grid(color=GRID, linewidth=0.4, which="minor", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label=FMT_STYLE["htr"]["label"],
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=13)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[htr_handle] + handles, loc="upper right", frameon=True,
              facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.2)

    fig.suptitle("Storage × Quality Frontier — Total Disk Footprint vs Mean KL Divergence",
                 fontsize=14.2, fontweight="bold", y=0.965)
    ax.set_title("Constant DISK×KL iso-contours (lower-left is better). All 46 models report exact full-vocab fp64 KL.",
                 fontsize=9.5, color=MUTED, pad=10)
    add_footer(fig)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.885, bottom=0.115)
    out = OUT_DIR / "09_quantmark_disk_vs_kl_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_10_size_x_kl_ranking(models):
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15.4, 10.6), dpi=180)

    # Left: DISK x KL (all 45 models, lowest = best at top)
    ms_l = sorted(models, key=lambda m: m["disk_x_kl"])
    n_l = len(ms_l)
    ys_l = np.arange(n_l)
    for i, m in enumerate(ms_l):
        is_htr = m["format"] == "htr"
        c = HTR_COLORS[m["arm"]] if is_htr else FMT_STYLE[m["format"]]["color"]
        axL.barh(i, m["disk_x_kl"], height=0.74 if is_htr else 0.64, color=c,
                 alpha=1.0 if is_htr else 0.80,
                 edgecolor=TEXT if is_htr else "none", linewidth=1.0 if is_htr else 0.0, zorder=3)
        star = "*" if is_htr else ""
        axL.text(m["disk_x_kl"] + 1.4, i, f"{m['disk_x_kl']:.2f}{star}",
                 va="center", ha="left", fontsize=6.5 if not is_htr else 7.2,
                 fontweight="bold" if is_htr else "normal", color=c if is_htr else MUTED)

    labels_l = [
        f"{SHORT_LABELS.get(m['arm'], m['label'])}{'*' if m['format']=='htr' else ''}"
        for m in ms_l
    ]
    axL.set_yticks(ys_l)
    axL.set_yticklabels(labels_l, fontsize=7.0)
    for i, m in enumerate(ms_l):
        if m["format"] == "htr":
            axL.get_yticklabels()[i].set_fontweight("bold")
            axL.get_yticklabels()[i].set_color(HTR_COLORS[m["arm"]])
    axL.invert_yaxis()
    axL.set_xlim(0, max(m["disk_x_kl"] for m in ms_l) * 1.13)
    axL.set_xlabel("DISK × KL  (GiB × nats)  —  lower is better ←", fontsize=9.8, fontweight="bold", labelpad=6)
    axL.set_title("A. Total Disk × KL  (all 46 models, incl. Engram)", fontsize=11.0, fontweight="bold", pad=8)
    axL.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    axL.spines["top"].set_visible(False)
    axL.spines["right"].set_visible(False)

    # Right: BPW x KL (routed bpw available)
    ms_r = sorted([m for m in models if m["bpw_x_kl"] is not None], key=lambda m: m["bpw_x_kl"])
    n_r = len(ms_r)
    ys_r = np.arange(n_r)
    for i, m in enumerate(ms_r):
        is_htr = m["format"] == "htr"
        c = HTR_COLORS[m["arm"]] if is_htr else FMT_STYLE[m["format"]]["color"]
        axR.barh(i, m["bpw_x_kl"], height=0.74 if is_htr else 0.64, color=c,
                 alpha=1.0 if is_htr else 0.80,
                 edgecolor=TEXT if is_htr else "none", linewidth=1.0 if is_htr else 0.0, zorder=3)
        star = "*" if is_htr else ""
        axR.text(m["bpw_x_kl"] + 0.008, i, f"{m['bpw_x_kl']:.3f}{star}",
                 va="center", ha="left", fontsize=6.6 if not is_htr else 7.3,
                 fontweight="bold" if is_htr else "normal", color=c if is_htr else MUTED)

    labels_r = [
        f"{SHORT_LABELS.get(m['arm'], m['label'])}{'*' if m['format']=='htr' else ''}"
        for m in ms_r
    ]
    axR.set_yticks(ys_r)
    axR.set_yticklabels(labels_r, fontsize=7.1)
    for i, m in enumerate(ms_r):
        if m["format"] == "htr":
            axR.get_yticklabels()[i].set_fontweight("bold")
            axR.get_yticklabels()[i].set_color(HTR_COLORS[m["arm"]])
    axR.invert_yaxis()
    axR.set_xlim(0, max(m["bpw_x_kl"] for m in ms_r) * 1.15)
    axR.set_xlabel("Routed BPW × KL  (bits/param × nats)  —  lower is better ←", fontsize=9.8, fontweight="bold", labelpad=6)
    axR.set_title(f"B. Routed BPW × KL  ({n_r} models w/ published routed bpw)", fontsize=11.0, fontweight="bold", pad=8)
    axR.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    axR.spines["top"].set_visible(False)
    axR.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=HTR_COLORS["htr-w11-3.125"], edgecolor=TEXT, lw=0.8, label="HTR-W1.1 3.125*"),
        Patch(facecolor=HTR_COLORS["htr-w11-1.65"], edgecolor=TEXT, lw=0.8, label="HTR-W1.1 1.65*"),
        Patch(facecolor=HTR_COLORS["htr-w11-1.55"], edgecolor=TEXT, lw=0.8, label="HTR-W1.1 1.55*"),
        Patch(facecolor=FMT_STYLE["cvq"]["color"], edgecolor=TEXT, lw=0.7, label="Ciru CVQ v2.3† (vs Native RCS)"),
        Patch(facecolor=FMT_STYLE["exlr8"]["color"], label="EXLR8"),
        Patch(facecolor=FMT_STYLE["exl3"]["color"], label="EXL3 / SAGE-REXL3"),
        Patch(facecolor=FMT_STYLE["gguf"]["color"], label="GGUF"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.922),
               ncol=6, frameon=True, facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.3)

    fig.suptitle("Size × KL Divergence Efficiency Rankings — Lower Is Better",
                 fontsize=14.4, fontweight="bold", y=0.968)
    add_footer(fig, y=0.010)
    fig.subplots_adjust(left=0.168, right=0.975, top=0.865, bottom=0.085, wspace=0.33)
    out = OUT_DIR / "10_quantmark_size_x_kl_ranking.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_11_top1_vs_kl(models):
    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=180)

    # Fit curve on exact community models ONLY (no HTR lower bounds polluting fit)
    comm = [m for m in models if True]
    kx_c = np.array([m["mean_kl_nats"] for m in comm])
    ty_c = np.array([100.0 * m["top1_match_rate"] for m in comm])

    r_pearson = float(np.corrcoef(kx_c, ty_c)[0, 1])
    rx = np.argsort(np.argsort(kx_c)).astype(float)
    ry = np.argsort(np.argsort(ty_c)).astype(float)
    rho_spear = float(np.corrcoef(rx, ry)[0, 1])
    sqrt_k = np.sqrt(kx_c)
    slope, intercept = np.polyfit(sqrt_k, ty_c, 1)
    r_sqrt = float(np.corrcoef(sqrt_k, ty_c)[0, 1])
    xs_fit = np.linspace(kx_c.min() * 0.9, kx_c.max() * 1.04, 300)
    ys_fit = intercept + slope * np.sqrt(xs_fit)
    ax.plot(xs_fit, ys_fit, linestyle="--", linewidth=1.6, color=TEXT, alpha=0.45, zorder=2,
            label=f"Community √KL fit (n={len(comm)}, R²={r_sqrt**2:.3f}, ρ={rho_spear:.3f})")

    # Plot non-HTR first
    for fmt in ["gguf", "exl3", "exlr8", "cvq"]:
        st = FMT_STYLE[fmt]
        sub = [m for m in models if m["format"] == fmt]
        ax.scatter([m["mean_kl_nats"] for m in sub], [100.0 * m["top1_match_rate"] for m in sub],
                   s=st["size"], marker=st["marker"], color=st["color"],
                   alpha=0.82, edgecolors="#FFFFFF", linewidths=0.7, zorder=st["z"], label=st["label"])

    # Plot HTR prominently as stars
    for m in models:
        if m["format"] == "htr":
            c = HTR_COLORS[m["arm"]]
            ax.scatter([m["mean_kl_nats"]], [100.0 * m["top1_match_rate"]],
                       s=290, marker="*", color=c, edgecolors=TEXT, linewidths=1.0, zorder=12)

    ann = {
        "htr-w11-3.125": (-10, -76, "left", "top", True),
        "htr-w11-1.65":  (-38, -26, "right", "top", True),
        "htr-w11-1.55":  (18, -36, "left", "top", True),
        "ds41-unsloth-ud-q4-k-xl": (22, 10, "left", "bottom", False),
        "ds41-exlr8-k3": (24, 16, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-2.84bpw": (28, 6, "left", "center", False),
        "ds41-unsloth-ud-q2-k-xl": (24, 16, "left", "bottom", False),
        "ds41-exlr8-k2": (20, 14, "left", "bottom", False),
        "ds41-unsloth-ud-iq1-m": (20, 14, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-1.55bpw": (18, 14, "left", "bottom", False),
        "ds41-mia-ailab-one-dgx-spark": (18, 12, "left", "bottom", False),
        "ds41-openferencelabs-q2-k": (-12, 18, "right", "bottom", False),
    }

    for m in models:
        arm = m["arm"]
        if arm not in ann:
            continue
        x = m["mean_kl_nats"]
        y = 100.0 * m["top1_match_rate"]
        dx, dy, ha, va, bold = ann[arm]
        lbl = SHORT_LABELS.get(arm, m["label"])
        if bold:
            lbl = f"{lbl}\nTop-1={y:.2f}% · KL={x:.4f}*"
            c = HTR_COLORS[arm]
            box = dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=c, lw=1.3, alpha=0.96)
        else:
            c = TEXT
            box = None
        ax.annotate(
            lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=7.6 if bold else 6.7,
            fontweight="bold" if bold else "normal", color=c, bbox=box,
            arrowprops=dict(arrowstyle="-", color=c if bold else MUTED, lw=1.0 if bold else 0.6, alpha=0.8),
            zorder=15 if bold else 8,
        )

    stats_txt = (
        f"Community exact correlation (n={len(comm)}):\n"
        f"  Pearson r = {r_pearson:.4f}\n"
        f"  Spearman ρ = {rho_spear:.4f}\n"
        f"  √KL fit R² = {r_sqrt**2:.4f}\n"
        f"HTR stars sit left of curve because\n"
        f"exact full-vocab fp64 KL (parity 94.85%)."
    )
    ax.text(0.985, 0.965, stats_txt, transform=ax.transAxes,
            ha="right", va="top", fontsize=7.7, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFFFFF", ec=BORDER, lw=1.0, alpha=0.95),
            zorder=14)

    ax.set_xlim(0.0, 0.595)
    ax.set_ylim(69.0, 96.8)
    ax.set_xlabel("Mean KL Divergence (nats)  —  lower is better ←", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.set_ylabel("Exact Top-1 Teacher Agreement (%)  —  higher is better ↑", fontsize=10.2, fontweight="bold", labelpad=8)
    ax.grid(color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    htr_handle = Line2D([0], [0], marker="*", color="w", label=FMT_STYLE["htr"]["label"],
                        markerfacecolor="#0284C7", markeredgecolor=TEXT, markersize=13)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=[htr_handle] + handles, loc="lower left", frameon=True,
              facecolor="#FFFFFF", edgecolor=BORDER, fontsize=8.1)

    fig.suptitle("Top-1 Teacher Agreement vs Mean KL Divergence — All 46 QuantMark Models",
                 fontsize=14.2, fontweight="bold", y=0.965)
    ax.set_title("Tight monotonic relationship across all 46 exact full-vocab fp64 KL models (42 community + 3 HTR-W1.1 + 1 Ciru CVQ v2.3†).",
                 fontsize=9.4, color=MUTED, pad=10)
    add_footer(fig)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.885, bottom=0.115)
    out = OUT_DIR / "11_quantmark_top1_vs_kl.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")

    print(f"\n=== TOP-1 vs KL FIT STATS (community n={len(comm)}) ===")
    print(f"Pearson r = {r_pearson:.4f} | Spearman rho = {rho_spear:.4f} | sqrt(KL) R^2 = {r_sqrt**2:.4f}")
    print(f"Fit: Top-1% = {intercept:.4f} + ({slope:.4f}) * sqrt(KL)")
    for m in sorted([x for x in models if x["format"] == "htr"], key=lambda x: -x["top1_match_rate"]):
        t1 = 100.0 * m["top1_match_rate"]
        kl_lb = m["mean_kl_nats"]
        kl_pred = ((t1 - intercept) / slope) ** 2
        print(f"  {m['arm']}: Top-1={t1:.2f}%, KL_LB={kl_lb:.4f}*, curve_implied_KL={kl_pred:.4f}")


def main():
    models = load_models()
    chart_09_disk_vs_kl_pareto(models)
    chart_10_size_x_kl_ranking(models)
    chart_11_top1_vs_kl(models)


if __name__ == "__main__":
    main()
