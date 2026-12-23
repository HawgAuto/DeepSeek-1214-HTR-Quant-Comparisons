#!/usr/bin/env python3
"""Generate Size × KLD Pareto & Efficiency Ranking charts (09–10)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "quantmark_ds41_comparison.json"
OUT_DIR = ROOT / "charts"

BG = "#0F172A"
PANEL_BG = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GRID = "#334155"

FMT_COLOR = {
    "htr":   "#22D3EE",
    "exlr8": "#A78BFA",
    "exl3":  "#F59E0B",
    "gguf":  "#64748B",
}
FMT_LABEL = {
    "htr":   "HTR-W1.1 (ours, * = top-20 LB)",
    "exlr8": "EXLR8",
    "exl3":  "EXL3 / SAGE-REXL3",
    "gguf":  "GGUF (Unsloth, AtomicChat, etc.)",
}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL_BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
        "grid.color": GRID,
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "savefig.facecolor": BG,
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


def chart_09_disk_vs_kl_pareto(models):
    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=180)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.85, bottom=0.12)

    # Constant DISK×KL iso-contours
    xs = np.linspace(195, 495, 250)
    for c, ls in [(9.0, ":"), (15.0, ":"), (25.0, ":"), (35.0, ":")]:
        ys = c / xs
        ax.plot(xs, ys, color="#475569", lw=0.9, ls=ls, alpha=0.55, zorder=1)
        tx = 482
        ty = c / tx
        if 0.015 <= ty <= 0.55:
            ax.text(tx, ty * 1.07, f"DISK×KL={c:.0f}", fontsize=7.0, color="#64748B",
                    ha="right", va="bottom", style="italic")

    # Pareto frontier (all 45)
    pts = [(m["disk_size_gib"], m["mean_kl_nats"], m) for m in models]
    front = pareto_lower_left(pts)
    fx = [p[0] for p in front]
    fy = [p[1] for p in front]
    ax.plot(fx, fy, color="#38BDF8", lw=1.8, ls="--", alpha=0.75, zorder=2, label="_nolegend_")

    for m in models:
        is_htr = m["format"] == "htr"
        c = FMT_COLOR[m["format"]]
        ax.scatter(
            m["disk_size_gib"], m["mean_kl_nats"],
            s=175 if is_htr else 62,
            c=c,
            marker="D" if is_htr else "o",
            edgecolors="#FFFFFF" if is_htr else "#0F172A",
            linewidths=1.5 if is_htr else 0.7,
            zorder=6 if is_htr else 4,
            alpha=1.0 if is_htr else 0.88,
        )

    ann = {
        "htr-w11-3.125": (-24, -18, "right", "top", True),
        "htr-w11-1.65":  (34, -28, "left", "top", True),
        "htr-w11-1.55":  (16, 92, "left", "bottom", True),
        "ds41-atomicchat-ad-mxfp4": (-14, -16, "right", "top", False),
        "ds41-mxxm-mxfp4": (-10, 12, "right", "bottom", False),
        "ds41-unsloth-ud-q4-k-xl": (-10, -14, "right", "top", False),
        "ds41-unsloth-ud-q3-k-xl": (6, 12, "left", "bottom", False),
        "ds41-exlr8-k4": (-8, 12, "right", "bottom", False),
        "ds41-atomicchat-ad-q3-k": (-12, -10, "right", "top", False),
        "ds41-exlr8-k3": (10, 8, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-2.84bpw": (10, 10, "left", "bottom", False),
        "ds41-unsloth-ud-q2-k-xl": (10, 14, "left", "bottom", False),
        "ds41-magnitudedev-iq3-xxs": (-16, 6, "right", "bottom", False),
        "ds41-xylolabs-256gb": (-2, -52, "left", "top", False),
        "ds41-unsloth-ud-iq1-m": (10, 12, "left", "bottom", False),
        "ds41-unsloth-ud-iq1-s": (10, 10, "left", "bottom", False),
        "ds41-vcruz305-sage-rexl3-1.55bpw": (10, -8, "left", "top", False),
        "ds41-mia-ailab-one-dgx-spark": (10, 10, "left", "bottom", False),
        "ds41-openferencelabs-q2-k": (10, -6, "left", "top", False),
    }

    short = {
        "htr-w11-3.125": "HTR-W1.1 3.125\n307.6 GiB | KL=0.0304*",
        "htr-w11-1.65":  "HTR-W1.1 1.65\n213.9 GiB | KL=0.1568*",
        "htr-w11-1.55":  "HTR-W1.1 1.55\n208.0 GiB | KL=0.1704*",
        "ds41-atomicchat-ad-mxfp4": "AD-MXFP4 (0.0203)",
        "ds41-mxxm-mxfp4": "mxxm MXFP4",
        "ds41-unsloth-ud-q4-k-xl": "Unsloth UD-Q4_K_XL",
        "ds41-unsloth-ud-q3-k-xl": "UD-Q3_K_XL",
        "ds41-exlr8-k4": "EXLR8 k4",
        "ds41-atomicchat-ad-q3-k": "AD-Q3_K",
        "ds41-exlr8-k3": "EXLR8 k3",
        "ds41-vcruz305-sage-rexl3-2.84bpw": "SAGE 2.84",
        "ds41-unsloth-ud-q2-k-xl": "Unsloth UD-Q2_K_XL",
        "ds41-magnitudedev-iq3-xxs": "magdev IQ3_XXS",
        "ds41-xylolabs-256gb": "Xylolabs 256GB",
        "ds41-unsloth-ud-iq1-m": "UD-IQ1_M",
        "ds41-unsloth-ud-iq1-s": "UD-IQ1_S",
        "ds41-vcruz305-sage-rexl3-1.55bpw": "SAGE 1.55",
        "ds41-mia-ailab-one-dgx-spark": "Mia 1.55",
        "ds41-openferencelabs-q2-k": "Openference Q2_K",
    }

    by_id = {m["arm"]: m for m in models}
    for mid, (dx, dy, ha, va, is_htr) in ann.items():
        if mid not in by_id:
            continue
        m = by_id[mid]
        ax.annotate(
            short[mid],
            xy=(m["disk_size_gib"], m["mean_kl_nats"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.1 if is_htr else 7.2,
            fontweight="bold" if is_htr else "normal",
            color="#ECFEFF" if is_htr else MUTED,
            ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.26", fc="#0E7490" if is_htr else PANEL_BG,
                      ec="#22D3EE" if is_htr else "none", alpha=0.92 if is_htr else 0.72,
                      lw=1.1 if is_htr else 0),
            arrowprops=dict(arrowstyle="-", color="#22D3EE" if is_htr else "#64748B",
                            lw=1.0 if is_htr else 0.6, alpha=0.85),
            zorder=8 if is_htr else 5,
        )

    ax.set_yscale("log")
    ax.set_xlim(192, 495)
    ax.set_ylim(0.015, 0.72)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3g"))
    ax.set_xlabel("Total Disk Footprint (GiB, incl. Engram)  ←  smaller is better", fontsize=11, labelpad=8)
    ax.set_ylabel("Mean KL Divergence (nats, log scale)  ←  lower is better", fontsize=11, labelpad=8)
    ax.grid(True, which="major")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor=FMT_COLOR["htr"],
               markeredgecolor="#FFFFFF", markersize=9, label=FMT_LABEL["htr"]),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FMT_COLOR["exlr8"],
               markeredgecolor="#0F172A", markersize=7.5, label=FMT_LABEL["exlr8"]),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FMT_COLOR["exl3"],
               markeredgecolor="#0F172A", markersize=7.5, label=FMT_LABEL["exl3"]),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FMT_COLOR["gguf"],
               markeredgecolor="#0F172A", markersize=7.5, label=FMT_LABEL["gguf"]),
        Line2D([0], [0], color="#38BDF8", lw=1.8, ls="--", label="Lower-left Pareto frontier (size vs KL*)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True,
              facecolor=PANEL_BG, edgecolor=GRID, fontsize=8.3)

    fig.text(0.08, 0.94, "DeepSeek-V4.1-Flash-1214 — Disk Size vs KL Divergence Pareto Frontier",
             fontsize=15.5, fontweight="bold", color=TEXT)
    fig.text(0.08, 0.895,
             "45 models · Dotted curves show constant DISK_GiB × KL iso-efficiency · Lower-left corner is optimal\n"
             "*HTR KL is top-20 intersection-tail lower bound (<= exact full-vocab fp64 KL); exact RunPod full-vocab rerun pending.",
             fontsize=8.9, color=MUTED)

    out = OUT_DIR / "09_quantmark_disk_vs_kl_pareto.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def chart_10_size_x_kl_ranking(models):
    by_disk = sorted(models, key=lambda m: m["disk_x_kl"])
    by_bpw = sorted(models, key=lambda m: m["bpw_x_kl"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 12.1), dpi=180)
    fig.subplots_adjust(left=0.19, right=0.97, top=0.86, bottom=0.055, wspace=0.46)

    for ax, rows, col, xlabel, title, fmt_val in [
        (ax1, by_disk, "disk_x_kl", "DISK_GiB × KL (lower = better size-quality product)",
         "Ranked by DISK_GiB × KL*", lambda v, s: f"{v:.2f}{s}"),
        (ax2, by_bpw, "bpw_x_kl", "RTD_BPW × KL (lower = better routed-bit-quality product)",
         "Ranked by RTD_BPW × KL*", lambda v, s: f"{v:.4f}{s}"),
    ]:
        # Show top 32 + bottom? No, show ALL 45 for 100% honesty!
        n = len(rows)
        y = np.arange(n)[::-1]
        vals = [m[col] for m in rows]
        colors = [FMT_COLOR[m["format"]] for m in rows]
        ax.barh(y, vals, color=colors, height=0.72, edgecolor="#0F172A", linewidth=0.35, zorder=3)

        labels = []
        for idx, m in enumerate(rows, 1):
            star = "*" if m["kl_mode"] != "exact_full_vocab" else ""
            lbl = m["label"].replace(" (lm4 Engram)", "")
            lbl = lbl.replace("DeepSeek-V4.1-Flash ", "")
            if len(lbl) > 27:
                lbl = lbl[:25] + "…"
            labels.append(f"{idx:>2}. {lbl}")
            ax.text(
                m[col] + (max(vals) * 0.012), y[idx - 1],
                fmt_val(m[col], star),
                va="center", ha="left",
                fontsize=6.4,
                fontweight="bold" if m["format"] == "htr" else "normal",
                color="#ECFEFF" if m["format"] == "htr" else MUTED,
                zorder=4,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.6)
        for tick, m in zip(ax.get_yticklabels(), rows):
            if m["format"] == "htr":
                tick.set_color("#22D3EE")
                tick.set_fontweight("bold")
            else:
                tick.set_color(TEXT)

        ax.set_xlim(0, max(vals) * 1.15)
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_xlabel(xlabel, fontsize=9.2, labelpad=6)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, loc="left")
        ax.grid(True, axis="x")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=FMT_COLOR["htr"], label=FMT_LABEL["htr"]),
        Patch(facecolor=FMT_COLOR["exlr8"], label=FMT_LABEL["exlr8"]),
        Patch(facecolor=FMT_COLOR["exl3"], label=FMT_LABEL["exl3"]),
        Patch(facecolor=FMT_COLOR["gguf"], label=FMT_LABEL["gguf"]),
    ]
    fig.legend(handles=legend_handles, loc="upper right", bbox_to_anchor=(0.97, 0.93),
               ncol=4, frameon=True, facecolor=PANEL_BG, edgecolor=GRID, fontsize=8.3)

    fig.text(0.03, 0.958, "DeepSeek-V4.1-Flash-1214 — All 45 Models Ranked by Size × KL*",
             fontsize=16, fontweight="bold", color=TEXT)
    fig.text(0.03, 0.926,
             "Left: total disk footprint (GiB, incl. Engram) × KL*  ·  Right: routed MoE bpw × KL*  ·  Lower is better\n"
             "*HTR-W1.1 KL is top-20 intersection-tail lower bound (<= exact full-vocab fp64 KL); exact apples-to-apples RunPod eval pending.",
             fontsize=8.6, color=MUTED)

    out = OUT_DIR / "10_quantmark_size_x_kl_ranking.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = load_models()
    chart_09_disk_vs_kl_pareto(models)
    chart_10_size_x_kl_ranking(models)


if __name__ == "__main__":
    main()
