#!/usr/bin/env python3
"""Generate 4 publication-grade comparison charts for 6 DeepSeek-V4.1-Flash-1214 quants."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data"

# Ordered best -> worst overall overlap-free KL
MODELS = [
    {
        "key": "htr_k3",
        "file": "k3plus_kld4_report.json",
        "label": "HTR K3Plus (3.13 bpw)",
        "short": "HTR K3Plus",
        "bpw": 3.125,
        "family": "HTR",
        "engram": "lm4 4-bit",
        "color": "#0F766E",
        "marker": "o",
        "hero": False,
    },
    {
        "key": "htr_165",
        "file": "k165_kld4_report.json",
        "label": "HTR 1.65 (1.65 bpw)",
        "short": "HTR 1.65",
        "bpw": 1.645,
        "family": "HTR",
        "engram": "lm4 4-bit",
        "color": "#0284C7",
        "marker": "o",
        "hero": False,
    },
    {
        "key": "htr_155v1",
        "file": "k155_v1_control_kld4_report.json",
        "label": "HTR 1.55v1 (1.55 bpw)",
        "short": "HTR 1.55v1",
        "bpw": 1.552,
        "family": "HTR",
        "engram": "lm4 4-bit",
        "color": "#2563EB",
        "marker": "o",
        "hero": True,
    },
    {
        "key": "sage",
        "file": "vcruz305_sage_rexl3_155_kld4_report.json",
        "label": "SAGE (1.55 bpw)",
        "short": "SAGE 1.55",
        "bpw": 1.550,
        "family": "EXL3",
        "engram": "raw FP8",
        "color": "#D97706",
        "marker": "D",
        "hero": False,
    },
    {
        "key": "mia",
        "file": "mia_exl3_155_fp8_engram_kld4_report.json",
        "label": "Mia (1.55 bpw)",
        "short": "Mia 1.55",
        "bpw": 1.550,
        "family": "EXL3",
        "engram": "raw FP8",
        "color": "#EA580C",
        "marker": "s",
        "hero": False,
    },
    {
        "key": "tekos",
        "file": "tekosml_exl3_160_kld4_report.json",
        "label": "tekosML (1.60 bpw)",
        "short": "tekosML 1.60",
        "bpw": 1.600,
        "family": "EXL3",
        "engram": "raw FP8",
        "color": "#DC2626",
        "marker": "^",
        "hero": False,
    },
]

DOMAINS = [
    ("agentic_4k", "Agentic 4K"),
    ("code_4k", "Code 4K"),
    ("factual_2k", "Factual 2K"),
    ("reasoning_2k", "Reasoning 2K"),
    ("long_doc_8k", "Long Doc 8K"),
    ("multilingual_2k", "Multilingual 2K"),
]

BG_FIG = "#FFFFFF"
BG_AX = "#F8FAFC"
GRID = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#475569"
BORDER = "#CBD5E1"
FOOTER = (
    "DeepSeek-V4.1-Flash-1214  |  Official FP8/FP4 Teacher  |  "
    "6-Domain Disjoint Eval (182,043 overlap-free tokens, full-vocab fp64 KL)  |  "
    "HTR = 4-bit lm4 Engram (~103 GiB) vs EXL3 = raw FP8 Engram (~189 GiB)"
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AX,
    "savefig.facecolor": BG_FIG,
})


def load_all() -> list[dict]:
    loaded = []
    for m in MODELS:
        raw = json.loads((DATA_DIR / m["file"]).read_text())
        assert raw["eval_set"]["sha256"].startswith("c4dabf0c0769"), f"SHA mismatch in {m['file']}"
        loaded.append({**m, "data": raw})
    return loaded


def style_ax(ax, grid_axis="x"):
    ax.set_facecolor(BG_AX)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.85, zorder=0)
    ax.set_axisbelow(True)


def add_footer(fig, y=0.012):
    fig.text(0.5, y, FOOTER, ha="center", va="bottom", fontsize=8.5, color=MUTED, style="italic")


def chart1_overall_dashboard(items: list[dict]):
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8), dpi=220)
    fig.subplots_adjust(left=0.145, right=0.965, top=0.855, bottom=0.095, wspace=0.32, hspace=0.34)

    y = np.arange(len(items))[::-1]  # best at top
    ylabels = [f"{it['label']}\n[{it['engram']}]" for it in items]
    colors = [it["color"] for it in items]
    ovf = [it["data"]["overlap_free"]["6DOM_OVERALL"] for it in items]
    t_ppl = ovf[0]["ppl_teacher"]
    kl_155 = next(it["data"]["overlap_free"]["6DOM_OVERALL"]["kl_mean"] for it in items if it["key"] == "htr_155v1")

    def decorate_rows(ax):
        # Subtle band behind HTR (top 3) vs EXL3 (bottom 3) + divider line
        ax.axhspan(2.5, 5.55, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.axhspan(-0.55, 2.5, color="#FFF7ED", alpha=0.45, zorder=0)
        ax.axhline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
        ax.set_ylim(-0.62, 5.75)
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=9.0, fontweight="medium")
        for tick_lbl, it in zip(ax.get_yticklabels(), items):
            if it["hero"]:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color("#1D4ED8")

    # (A) Mean KL
    ax = axes[0, 0]
    style_ax(ax, "x")
    decorate_rows(ax)
    vals = [o["kl_mean"] for o in ovf]
    bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    for b, it, v in zip(bars, items, vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.8)
        extra = ""
        if it["family"] == "EXL3":
            pct = (kl_155 - v) / v * 100.0
            extra = f"  (1.55v1: {pct:.1f}%)"
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.4f}{extra}",
                va="center", ha="left", fontsize=8.5,
                fontweight="bold" if it["hero"] else "medium", color=TEXT)
    ax.set_xlim(0, max(vals) * 1.38)
    ax.set_title("(A) Mean KL Divergence  (lower is better)", loc="left", pad=10)
    ax.set_xlabel("Full-vocab fp64 KL (nats/token)", fontsize=9.2)

    # (B) Top-1 Agreement
    ax = axes[0, 1]
    style_ax(ax, "x")
    decorate_rows(ax)
    vals = [o["top1_pct"] for o in ovf]
    bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    for b, it, v in zip(bars, items, vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.8)
        ax.text(v + 0.30, b.get_y() + b.get_height() / 2, f"{v:.2f}%",
                va="center", ha="left", fontsize=8.8,
                fontweight="bold" if it["hero"] else "medium", color=TEXT)
    ax.set_xlim(75, 96.5)
    ax.set_title("(B) Top-1 Teacher Agreement  (higher is better)", loc="left", pad=10)
    ax.set_xlabel("Top-1 match rate (%)", fontsize=9.2)

    # (C) Top-5 Hit Rate
    ax = axes[1, 0]
    style_ax(ax, "x")
    decorate_rows(ax)
    vals = [o["top5_pct"] for o in ovf]
    bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    for b, it, v in zip(bars, items, vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.8)
        ax.text(v + 0.10, b.get_y() + b.get_height() / 2, f"{v:.2f}%",
                va="center", ha="left", fontsize=8.8,
                fontweight="bold" if it["hero"] else "medium", color=TEXT)
    ax.set_xlim(93.5, 100.85)
    ax.set_title("(C) Top-5 Hit Rate (teacher argmax in student top-5)", loc="left", pad=10)
    ax.set_xlabel("Top-5 hit rate (%)", fontsize=9.2)

    # (D) Student Perplexity
    ax = axes[1, 1]
    style_ax(ax, "x")
    decorate_rows(ax)
    vals = [o["ppl_student"] for o in ovf]
    bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax.axvline(t_ppl, color="#0F172A", linestyle="--", linewidth=1.4, zorder=4)
    ax.text(t_ppl, 5.66, f"Teacher: {t_ppl:.3f}", ha="center", va="top",
            fontsize=7.9, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#94A3B8", alpha=0.98),
            zorder=5)
    for b, it, v in zip(bars, items, vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.8)
        dv = v - t_ppl
        ax.text(v + 0.022, b.get_y() + b.get_height() / 2, f"{v:.3f}  (+{dv:.3f})",
                va="center", ha="left", fontsize=8.5,
                fontweight="bold" if it["hero"] else "medium", color=TEXT)
    ax.set_xlim(3.38, 4.72)
    ax.set_title("(D) Student Perplexity vs Teacher  (lower is better)", loc="left", pad=10)
    ax.set_xlabel("Perplexity (exp(mean NLL))", fontsize=9.2)

    # Small band legend near top
    htr_patch = mpatches.Patch(facecolor="#EFF6FF", edgecolor="#93C5FD", label="HTR-W1.1 (lm4 4-bit Engram)")
    exl_patch = mpatches.Patch(facecolor="#FFF7ED", edgecolor="#FDBA74", label="Community EXL3 / REXL3 (raw FP8 Engram)")
    fig.legend(handles=[htr_patch, exl_patch], loc="upper center", bbox_to_anchor=(0.555, 0.928),
               ncol=2, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=9.2)

    fig.suptitle("DeepSeek-V4.1-Flash-1214  —  Overall 6-Domain KLD4 Comparison",
                 fontsize=16, fontweight="bold", y=0.972, x=0.555)
    add_footer(fig)
    out = OUT_DIR / "01_overall_dashboard.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def chart2_per_domain_breakdown(items: list[dict]):
    fig, (ax_kl, ax_t1) = plt.subplots(2, 1, figsize=(17.2, 10.8), dpi=220, sharex=True)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.835, bottom=0.10, hspace=0.24)

    n_dom = len(DOMAINS)
    n_mod = len(items)
    x = np.arange(n_dom)
    total_w = 0.80
    bw = total_w / n_mod
    offsets = (np.arange(n_mod) - (n_mod - 1) / 2.0) * bw

    # Top subplot: Mean KL
    style_ax(ax_kl, "y")
    max_kl = 0.0
    for i, it in enumerate(items):
        vals = [it["data"]["overlap_free"][dk]["kl_mean"] for dk, _ in DOMAINS]
        max_kl = max(max_kl, max(vals))
        bars = ax_kl.bar(x + offsets[i], vals, width=bw * 0.92, color=it["color"],
                         edgecolor="#1E3A8A" if it["hero"] else "white",
                         linewidth=1.5 if it["hero"] else 0.5,
                         label=f"{it['label']} [{it['engram']}]", zorder=3)
        for b, v in zip(bars, vals):
            ax_kl.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                       ha="center", va="bottom", rotation=90, fontsize=7.0,
                       fontweight="bold" if it["hero"] else "normal", color=TEXT)
    ax_kl.set_ylim(0, max_kl * 1.24)
    ax_kl.set_ylabel("Mean KL (nats/token)", fontsize=10.5)
    ax_kl.set_title("Overlap-Free Mean KL Divergence by Domain  (lower is better)", loc="left", pad=8)

    # Bottom subplot: Top-1 %
    style_ax(ax_t1, "y")
    min_t1 = 100.0
    for i, it in enumerate(items):
        vals = [it["data"]["overlap_free"][dk]["top1_pct"] for dk, _ in DOMAINS]
        min_t1 = min(min_t1, min(vals))
        bars = ax_t1.bar(x + offsets[i], vals, width=bw * 0.92, color=it["color"],
                         edgecolor="#1E3A8A" if it["hero"] else "white",
                         linewidth=1.5 if it["hero"] else 0.5, zorder=3)
        for b, v in zip(bars, vals):
            ax_t1.text(b.get_x() + b.get_width() / 2, v + 0.45, f"{v:.1f}",
                       ha="center", va="bottom", rotation=90, fontsize=7.0,
                       fontweight="bold" if it["hero"] else "normal", color=TEXT)
    y_lo = max(50.0, np.floor((min_t1 - 4.0) / 5.0) * 5.0)
    ax_t1.set_ylim(y_lo, 103.8)
    ax_t1.set_ylabel("Top-1 Agreement (%)", fontsize=10.5)
    ax_t1.set_title("Overlap-Free Top-1 Teacher Agreement (%) by Domain  (higher is better)", loc="left", pad=8)
    ax_t1.set_xticks(x)
    ax_t1.set_xticklabels([dl for _, dl in DOMAINS], fontsize=10.8, fontweight="bold", color=TEXT)

    # Subtle vertical separators between domains
    for ax in (ax_kl, ax_t1):
        for s in range(n_dom - 1):
            ax.axvline(s + 0.5, color="#CBD5E1", linestyle="-", linewidth=0.7, alpha=0.65, zorder=1)

    handles, labels = ax_kl.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.922),
               ncol=3, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=9.2,
               columnspacing=1.6, handlelength=1.8)
    fig.suptitle("Per-Domain KLD4 Breakdown Across All 6 Evaluation Domains",
                 fontsize=16, fontweight="bold", y=0.972, x=0.52)
    add_footer(fig)
    out = OUT_DIR / "02_per_domain_breakdown.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def chart3_bpw_efficiency_frontier(items: list[dict]):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 7.2), dpi=220)
    fig.subplots_adjust(left=0.068, right=0.972, top=0.82, bottom=0.145, wspace=0.24)

    by_key = {it["key"]: it for it in items}
    ovf_of = lambda k: by_key[k]["data"]["overlap_free"]["6DOM_OVERALL"]

    # Left Panel: Low-bit efficiency frontier (1.52 - 1.68 bpw)
    style_ax(ax_l, "both")
    low_keys = ["htr_165", "htr_155v1", "sage", "mia", "tekos"]
    htr_low = sorted([by_key[k] for k in ("htr_155v1", "htr_165")], key=lambda z: z["bpw"])
    ax_l.plot([z["bpw"] for z in htr_low],
              [z["data"]["overlap_free"]["6DOM_OVERALL"]["kl_mean"] for z in htr_low],
              color="#2563EB", linestyle="--", linewidth=1.8, alpha=0.75, zorder=2, label="HTR-W1.1 curve")

    # K3Plus reference line
    k3_kl = ovf_of("htr_k3")["kl_mean"]
    ax_l.axhline(k3_kl, color="#0F766E", linestyle=":", linewidth=1.8, zorder=2)
    ax_l.text(1.668, k3_kl + 0.008, f"HTR K3Plus (3.125 bpw)  KL = {k3_kl:.4f}",
              ha="right", va="bottom", fontsize=8.4, fontweight="bold", color="#0F766E",
              bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#5EEAD4", lw=0.9))

    offsets_l = {
        "htr_155v1": (16, -24, "left", "top"),
        "htr_165":   (-10, -24, "right", "top"),
        "sage":      (18, -6, "left", "center"),
        "mia":       (18, 12, "left", "bottom"),
        "tekos":     (16, -4, "left", "center"),
    }
    for k in low_keys:
        it = by_key[k]
        kl = ovf_of(k)["kl_mean"]
        sz = 195 if it["hero"] else 145
        ax_l.scatter(it["bpw"], kl, s=sz, color=it["color"], marker=it["marker"],
                     edgecolors="#1E3A8A" if it["hero"] else "white",
                     linewidths=2.0 if it["hero"] else 1.2, zorder=4)
        dx, dy, ha, va = offsets_l[k]
        tag = f"{it['short']}\n{it['bpw']:.3f} bpw | KL {kl:.4f}"
        ax_l.annotate(
            tag,
            xy=(it["bpw"], kl), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.4,
            fontweight="bold" if it["hero"] else "medium", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=it["color"], alpha=0.95, lw=1.1 if it["hero"] else 0.8),
            arrowprops=dict(arrowstyle="-", color=it["color"], lw=1.0, alpha=0.8),
            zorder=5,
        )

    # Vertical bracket/callout noting 1.55 bpw gap
    kl_155 = ovf_of("htr_155v1")["kl_mean"]
    kl_tek = ovf_of("tekos")["kl_mean"]
    kl_sag = ovf_of("sage")["kl_mean"]
    kl_mia = ovf_of("mia")["kl_mean"]
    ax_l.text(
        1.531, 0.416,
        f"At 1.55 bpw, HTR 1.55v1 cuts KL by\n"
        f"• {(kl_155 - kl_sag)/kl_sag*100:.1f}% vs SAGE   • {(kl_155 - kl_mia)/kl_mia*100:.1f}% vs Mia\n"
        f"• tekosML uses +0.05 bpw yet has {kl_tek/kl_155:.2f}× KL",
        ha="left", va="top", fontsize=8.1, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#93C5FD", lw=1.0),
        zorder=5,
    )

    ax_l.set_xlim(1.525, 1.678)
    ax_l.set_ylim(0.03, 0.432)
    ax_l.set_xlabel("Routed Bits per Weight (bpw)", fontsize=10.5)
    ax_l.set_ylabel("Overlap-Free Mean KL (lower is better)", fontsize=10.5)
    ax_l.set_title("(A) Low-Bit Efficiency Frontier  (1.53–1.67 bpw)", loc="left", pad=10)

    # Right Panel: Full-range fidelity map (Mean KL vs Top-1 %)
    style_ax(ax_r, "both")
    # Connect HTR lineage
    htr_all = [by_key["htr_k3"], by_key["htr_165"], by_key["htr_155v1"]]
    ax_r.plot([z["data"]["overlap_free"]["6DOM_OVERALL"]["kl_mean"] for z in htr_all],
              [z["data"]["overlap_free"]["6DOM_OVERALL"]["top1_pct"] for z in htr_all],
              color="#0284C7", linestyle="--", linewidth=1.6, alpha=0.65, zorder=2)

    offsets_r = {
        "htr_k3":    (16, -2, "left", "center"),
        "htr_165":   (-14, 16, "right", "bottom"),
        "htr_155v1": (16, 12, "left", "bottom"),
        "sage":      (14, 24, "left", "bottom"),
        "mia":       (-22, -4, "right", "center"),
        "tekos":     (-12, -20, "right", "top"),
    }
    for it in items:
        o = it["data"]["overlap_free"]["6DOM_OVERALL"]
        kl, t1 = o["kl_mean"], o["top1_pct"]
        sz = 205 if it["hero"] else 150
        ax_r.scatter(kl, t1, s=sz, color=it["color"], marker=it["marker"],
                     edgecolors="#1E3A8A" if it["hero"] else "white",
                     linewidths=2.0 if it["hero"] else 1.2, zorder=4)
        dx, dy, ha, va = offsets_r[it["key"]]
        bpw_str = f"{it['bpw']:.3f}" if it["key"] == "htr_k3" else f"{it['bpw']:.2f}"
        ax_r.annotate(
            f"{it['short']}\n({bpw_str} bpw | {t1:.2f}%)",
            xy=(kl, t1), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.3,
            fontweight="bold" if it["hero"] else "medium", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=it["color"], alpha=0.95, lw=1.1 if it["hero"] else 0.8),
            arrowprops=dict(arrowstyle="-", color=it["color"], lw=1.0, alpha=0.8),
            zorder=5,
        )

    ax_r.set_xlim(0.035, 0.405)
    ax_r.set_ylim(78.3, 94.5)
    ax_r.set_xlabel("Overlap-Free Mean KL (lower is better  ←)", fontsize=10.5)
    ax_r.set_ylabel("Overlap-Free Top-1 Agreement % (higher is better  ↑)", fontsize=10.5)
    ax_r.set_title("(B) Full-Range Fidelity Map  (All 6 Models)", loc="left", pad=10)

    # Ideal corner hint
    ax_r.text(0.045, 79.35, "← Better fidelity (upper-left)", ha="left", va="bottom",
              fontsize=8.3, color=MUTED, style="italic")

    # Legend for marker shapes
    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markersize=9, label="HTR-W1.1 (lm4 4-bit Engram)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#D97706", markersize=8.5, label="SAGE-REXL3 (raw FP8 Engram)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#EA580C", markersize=8.5, label="Mia EXL3 (raw FP8 Engram)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#DC2626", markersize=9.5, label="tekosML EXL3 (raw FP8 Engram)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.515, 0.908),
               ncol=4, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.8, columnspacing=1.5)
    fig.suptitle("Bits-per-Weight Efficiency Frontier & Quality Continuum",
                 fontsize=16, fontweight="bold", y=0.968, x=0.515)
    add_footer(fig)
    out = OUT_DIR / "03_bpw_efficiency_frontier.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def chart4_tail_fidelity_quantiles(items: list[dict]):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16.0, 7.2), dpi=220)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.825, bottom=0.14, wspace=0.26)

    y = np.arange(len(items))[::-1]
    ylabels = [f"{it['label']}\n[{it['engram']}]" for it in items]
    colors = [it["color"] for it in items]
    ovf = [it["data"]["overlap_free"]["6DOM_OVERALL"] for it in items]
    p50_155 = next(it["data"]["overlap_free"]["6DOM_OVERALL"]["kl_median"] for it in items if it["key"] == "htr_155v1")

    def decorate_rows(ax):
        ax.axhspan(2.5, 5.55, color="#EFF6FF", alpha=0.55, zorder=0)
        ax.axhspan(-0.55, 2.5, color="#FFF7ED", alpha=0.45, zorder=0)
        ax.axhline(2.5, color="#94A3B8", linestyle=":", linewidth=1.1, zorder=1)
        ax.set_ylim(-0.62, 5.75)
        ax.set_yticks(y)

    # Left: Median (p50) KL
    style_ax(ax_l, "x")
    decorate_rows(ax_l)
    p50_vals = [o["kl_median"] for o in ovf]
    bars = ax_l.barh(y, p50_vals, height=0.60, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    for b, it, v in zip(bars, items, p50_vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.8)
        mult = f"  ({v/p50_155:.2f}× 1.55v1)" if it["family"] == "EXL3" else ""
        ax_l.text(v + 0.0012, b.get_y() + b.get_height() / 2, f"{v:.4f}{mult}",
                  va="center", ha="left", fontsize=8.6,
                  fontweight="bold" if it["hero"] else "medium", color=TEXT)
    ax_l.set_yticklabels(ylabels, fontsize=9.0)
    for tick_lbl, it in zip(ax_l.get_yticklabels(), items):
        if it["hero"]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#1D4ED8")
    ax_l.set_xlim(0, max(p50_vals) * 1.48)
    ax_l.set_xlabel("Median (p50) KL Divergence (nats/token)", fontsize=10.2)
    ax_l.set_title("(A) Typical-Token Fidelity — Median (p50) KL", loc="left", pad=10)

    # Right: Tail Drift — p95 and p99 KL side-by-side per model
    style_ax(ax_r, "x")
    decorate_rows(ax_r)
    h = 0.34
    p95_vals = [o["kl_p95"] for o in ovf]
    p99_vals = [o["kl_p99"] for o in ovf]
    b95 = ax_r.barh(y + h / 2, p95_vals, height=h, color=colors, edgecolor="white", linewidth=0.7, zorder=3, alpha=0.95)
    b99 = ax_r.barh(y - h / 2, p99_vals, height=h, color=colors, edgecolor="white", linewidth=0.7, zorder=3, alpha=0.48, hatch="///")
    for b, it, v in zip(b95, items, p95_vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.5)
        ax_r.text(v + 0.06, b.get_y() + b.get_height() / 2, f"p95: {v:.3f}",
                  va="center", ha="left", fontsize=7.9,
                  fontweight="bold" if it["hero"] else "medium", color=TEXT)
    for b, it, v in zip(b99, items, p99_vals):
        if it["hero"]:
            b.set_edgecolor("#1E3A8A")
            b.set_linewidth(1.5)
        ax_r.text(v + 0.06, b.get_y() + b.get_height() / 2, f"p99: {v:.3f}",
                  va="center", ha="left", fontsize=7.9, color=MUTED)
    ax_r.set_yticklabels([it["short"] for it in items], fontsize=9.2)
    for tick_lbl, it in zip(ax_r.get_yticklabels(), items):
        if it["hero"]:
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#1D4ED8")
    ax_r.set_xlim(0, max(p99_vals) * 1.24)
    ax_r.set_xlabel("Tail KL Divergence (nats/token)", fontsize=10.2)
    ax_r.set_title("(B) Tail Drift — p95 and p99 KL  (lower is better)", loc="left", pad=10)

    # Bar style legend for p95 vs p99
    leg_r = [
        mpatches.Patch(facecolor="#64748B", alpha=0.95, edgecolor="white", label="p95 KL (solid)"),
        mpatches.Patch(facecolor="#64748B", alpha=0.48, hatch="///", edgecolor="white", label="p99 KL (hatched)"),
    ]
    ax_r.legend(handles=leg_r, loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.5)

    fig.suptitle("Typical-Token & Tail KL Fidelity (p50 / p95 / p99)",
                 fontsize=16, fontweight="bold", y=0.955, x=0.55)
    add_footer(fig)
    out = OUT_DIR / "04_tail_fidelity_quantiles.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def chart0_full_range_fidelity_hero(items: list[dict]):
    fig, ax = plt.subplots(figsize=(11.2, 6.6), dpi=220)
    fig.subplots_adjust(left=0.095, right=0.965, top=0.80, bottom=0.145)
    style_ax(ax, "both")

    by_key = {it["key"]: it for it in items}
    htr_all = [by_key["htr_k3"], by_key["htr_165"], by_key["htr_155v1"]]
    ax.plot([z["data"]["overlap_free"]["6DOM_OVERALL"]["kl_mean"] for z in htr_all],
            [z["data"]["overlap_free"]["6DOM_OVERALL"]["top1_pct"] for z in htr_all],
            color="#0284C7", linestyle="--", linewidth=1.9, alpha=0.72, zorder=2)

    offsets = {
        "htr_k3":    (18, -2, "left", "center"),
        "htr_165":   (-16, 18, "right", "bottom"),
        "htr_155v1": (18, 12, "left", "bottom"),
        "sage":      (16, 26, "left", "bottom"),
        "mia":       (-24, -4, "right", "center"),
        "tekos":     (-14, -22, "right", "top"),
    }
    for it in items:
        o = it["data"]["overlap_free"]["6DOM_OVERALL"]
        kl, t1 = o["kl_mean"], o["top1_pct"]
        sz = 260 if it["hero"] else 190
        ax.scatter(kl, t1, s=sz, color=it["color"], marker=it["marker"],
                   edgecolors="#1E3A8A" if it["hero"] else "white",
                   linewidths=2.2 if it["hero"] else 1.4, zorder=4)
        dx, dy, ha, va = offsets[it["key"]]
        bpw_str = f"{it['bpw']:.3f}" if it["key"] == "htr_k3" else f"{it['bpw']:.2f}"
        ax.annotate(
            f"{it['short']} ({bpw_str} bpw)\nKL {kl:.4f}  |  Top-1 {t1:.2f}%",
            xy=(kl, t1), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=8.9,
            fontweight="bold" if it["hero"] else "medium", color=TEXT,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=it["color"], alpha=0.96, lw=1.3 if it["hero"] else 0.9),
            arrowprops=dict(arrowstyle="-", color=it["color"], lw=1.15, alpha=0.85),
            zorder=5,
        )

    ax.set_xlim(0.035, 0.405)
    ax.set_ylim(78.2, 94.5)
    ax.set_xlabel("Overlap-Free Mean KL Divergence  (lower is better  ←)", fontsize=10.8)
    ax.set_ylabel("Overlap-Free Top-1 Teacher Agreement %  (higher is better  ↑)", fontsize=10.8)
    ax.text(0.045, 79.1, "← Better fidelity (upper-left)", ha="left", va="bottom",
            fontsize=8.9, color=MUTED, style="italic")

    leg_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markersize=9.5, label="HTR-W1.1 (lm4 4-bit Engram)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#D97706", markersize=8.5, label="SAGE-REXL3 (raw FP8 Engram)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#EA580C", markersize=8.5, label="Mia EXL3 (raw FP8 Engram)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#DC2626", markersize=9.5, label="tekosML EXL3 (raw FP8 Engram)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.892),
               ncol=4, frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.3, columnspacing=1.2)
    fig.suptitle("DeepSeek-V4.1-Flash-1214  —  Full-Range Fidelity Map (HTR vs EXL3)",
                 fontsize=14.8, fontweight="bold", y=0.958, x=0.53)
    add_footer(fig, y=0.015)
    out = OUT_DIR / "00_full_range_fidelity_map.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    items = load_all()
    chart0_full_range_fidelity_hero(items)
    chart1_overall_dashboard(items)
    chart2_per_domain_breakdown(items)
    chart3_bpw_efficiency_frontier(items)
    chart4_tail_fidelity_quantiles(items)
    print("ALL_CHARTS_DONE")


if __name__ == "__main__":
    main()
