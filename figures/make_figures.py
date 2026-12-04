"""Publication-quality IEEE ICASSP 2027 figures for FLOPs Are Not Energy.

Designed at exact 1:1 IEEE two-column width (7.16 in) with TrueType fonts (fonttype=42)
for IEEE PDF eXpress compliance:
  - Fig 1 (fig1_scatter_4setup.{pdf,png}): 4-setup FLOP vs J/sample scatter + P2 fits
  - Fig 2 (fig2_stride_and_regime.{pdf,png}): same-FLOP stride lever & worst-case regimes
  - Fig 3 (fig3_transfer_calibration.{pdf,png}): zero-shot vs intercept-only transfer calibration
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
})

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "measurements", "raw")
OUT = HERE
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from analyze_extended import fit_pow_ps, load  # noqa: E402
from transfer_experiment import SETUP_FILES  # noqa: E402

C_NAVY = "#1F4E79"
C_TEAL = "#127C78"
C_RED = "#C0392B"
C_AMBER = "#D9822B"
C_SLATE = "#4A5560"

# 18 high-contrast, print-safe colors (no faint yellows/pastels/light greys)
HIGH_CONTRAST_18 = [
    "#1F4E79", "#C0392B", "#127C78", "#D97706", "#6B3FA0", "#2E7D32",
    "#AD1457", "#0277BD", "#8D4E2A", "#37474F", "#E65100", "#00838F",
    "#558B2F", "#4527A0", "#C62828", "#1565C0", "#6D4C41", "#283593",
]


def boot_ci(vals, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    med = float(np.median(arr))
    boots = np.median(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return med, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def make_fig1():
    """Fig 1: Readable 2x2 FLOP vs J/sample scatter (exact 7.16 in IEEE 2-column width)."""
    setups = [
        ("laptop_cpu", "(a) Laptop CPU (i7-11800H)", "224.3%", "1.9×"),
        ("a6000_gpu", "(b) RTX A6000 (Server 1)", "340.0%", "2.8×"),
        ("a6000_gpu2", "(c) RTX A6000 (Server 2)", "285.3%", "4.1×"),
        ("gpu_4090", "(d) RTX 4090 (Docker, 450 W)", "385.9%", "2.5×"),
    ]
    dfs = {k: load([os.path.join(RAW, SETUP_FILES[k])]) for k, _, _, _ in setups}
    fams = sorted(set().union(*[set(d["family"].unique()) for d in dfs.values()]))
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.65))
    for idx, (ax, (key, title, mape_str, mult_str)) in enumerate(zip(axes.flat, setups)):
        df = dfs[key]
        c, _ = fit_pow_ps(df)
        xmin, xmax = df["flops_per_sample"].min(), df["flops_per_sample"].max()
        ymin, ymax = df["j_per_sample_median"].min(), df["j_per_sample_median"].max()

        xs = np.logspace(np.log10(xmin), np.log10(xmax), 100)
        ys = np.exp(c[0] + c[1] * np.log(xs))
        ax.plot(xs, ys, color="#222222", linestyle="--", linewidth=1.15, alpha=0.82, zorder=1)

        for fi, fam in enumerate(fams):
            sub = df[df["family"] == fam]
            if len(sub):
                ax.scatter(
                    sub["flops_per_sample"], sub["j_per_sample_median"],
                    s=26, color=HIGH_CONTRAST_18[fi], marker=markers[fi % len(markers)],
                    edgecolors="white", linewidths=0.35, alpha=0.92,
                    label=fam, zorder=3,
                )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(xmin * (10 ** -0.22), xmax * (10 ** 0.22))
        ax.set_ylim(ymin * (10 ** -0.42), ymax * (10 ** 0.48))
        ax.grid(True, which="major", linestyle=":", linewidth=0.55, alpha=0.55)
        ax.set_title(title, fontweight="bold", pad=5)
        if idx >= 2:
            ax.set_xlabel("Nominal FLOPs per sample")

        ax.text(
            0.03, 0.95,
            f"P2 fit: slope $b_1$={c[1]:.2f}\nLOKF MAPE={mape_str}\nMed. mult={mult_str}",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.93),
        )

    fig.supylabel("Measured energy (J / sample)", fontsize=8.8, x=0.018, y=0.56)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="#222222", linestyle="--", linewidth=1.15))
    labels.append("P2 power-law")

    # 19 items -> clean 4 rows (5+5+5+4) centered cleanly
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False,
        fontsize=7.5, handletextpad=0.35, columnspacing=1.1,
        bbox_to_anchor=(0.52, 0.005),
    )
    fig.tight_layout(rect=[0.035, 0.145, 0.995, 0.995], h_pad=1.1, w_pad=1.1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig1_scatter_4setup.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote fig1_scatter_4setup.{pdf,png}")


def make_fig2():
    """Fig 2: (a) Same-FLOP stride energy ratios with 95% CIs vs Theorem 2 reference;
    (b) Access-regime & worst-family LOKF multiplicative error (P2 vs P3)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # --- Panel (a): Stride sweeps ---
    cpu_df = pd.read_csv(os.path.join(RAW, "layout_stride_sweep_cpu.csv"))
    strides_cpu = [2, 4, 8, 16]
    cpu_m, cpu_lo, cpu_hi = [], [], []
    for s in strides_cpu:
        m, lo, hi = boot_ci(cpu_df[cpu_df["stride"] == s]["ratio_over_contig"])
        cpu_m.append(m); cpu_lo.append(m - lo); cpu_hi.append(hi - m)

    t4090_1 = pd.read_csv(os.path.join(RAW, "triton_stride_4090.csv"))
    t4090_2 = pd.read_csv(os.path.join(RAW, "triton_stride_4090_session2.csv"))
    ta6000 = pd.read_csv(os.path.join(RAW, "triton_stride_a6000.csv"))

    s4090 = [2, 4, 8]
    g4090_m, g4090_lo, g4090_hi = [], [], []
    for s in s4090:
        vals = pd.concat([
            t4090_1[t4090_1["stride"] == s]["ratio_strided_over_contig"],
            t4090_2[t4090_2["stride"] == s]["ratio_strided_over_contig"],
        ])
        m, lo, hi = boot_ci(vals)
        g4090_m.append(m); g4090_lo.append(m - lo); g4090_hi.append(hi - m)

    sa6000 = [4, 16]
    ga6000_m, ga6000_lo, ga6000_hi = [], [], []
    for s in sa6000:
        m, lo, hi = boot_ci(ta6000[ta6000["stride"] == s]["ratio_strided_over_contig"])
        ga6000_m.append(m); ga6000_lo.append(m - lo); ga6000_hi.append(hi - m)

    ax1.plot(strides_cpu, [min(s, 8) for s in strides_cpu], color=C_SLATE, linestyle="--",
             linewidth=1.25, label="Thm. 2 ref. min(s, 8)")
    ax1.errorbar(strides_cpu, cpu_m, yerr=[cpu_lo, cpu_hi], color=C_RED, marker="o",
                 markersize=4.8, linewidth=1.5, capsize=3, label="CPU dot sweep")
    ax1.errorbar(s4090, g4090_m, yerr=[g4090_lo, g4090_hi], color=C_NAVY, marker="s",
                 markersize=4.8, linewidth=1.5, capsize=3, label="4090 Triton (fixed bin.)")
    ax1.errorbar(sa6000, ga6000_m, yerr=[ga6000_lo, ga6000_hi], color=C_TEAL, marker="^",
                 markersize=5.2, linewidth=1.5, capsize=3, label="A6000 Triton (fixed bin.)")

    ax1.axhline(1.0, color="#888888", linestyle=":", linewidth=0.95)
    ax1.text(11.3, 1.35, "1×", fontsize=7.0, color="#666666", ha="center", va="bottom")
    ax1.set_xscale("log", base=2)
    ax1.set_xlim(1.75, 18.5)
    ax1.set_xticks([2, 4, 8, 16])
    ax1.set_xticklabels(["2", "4", "8", "16"])
    ax1.set_ylim(0.0, 26.5)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    ax1.set_xlabel("Address stride $s$ (same nominal FLOPs)")
    ax1.set_ylabel("Energy ratio (strided / contiguous)")
    ax1.set_title("(a) Controlled same-FLOP stride lever", fontweight="bold", pad=34)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    # Place legend cleanly above Panel (a) axes, completely clear of all error bars
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
        fontsize=6.9, handletextpad=0.35, columnspacing=0.8,
    )

    # --- Panel (b): Worst kernel families (P2 vs P3 median mult error) ---
    with open(os.path.join(HERE, "regime_analysis.json"), encoding="utf-8") as fh:
        reg = json.load(fh)
    top8 = reg["worst_families_overall"][:8][::-1]
    labels = [
        f"{r['family']} (AI={r['median_ai']:.1f})" if r["median_ai"] >= 1
        else f"{r['family']} (AI={r['median_ai']:.2f})"
        for r in top8
    ]
    y = np.arange(len(top8))
    h = 0.36
    ax2.barh(y + h / 2, [r["p2_medmult"] for r in top8], height=h, color=C_RED, alpha=0.88, label="P2 (FLOP-only)")
    ax2.barh(y - h / 2, [r["p3_medmult"] for r in top8], height=h, color=C_NAVY, alpha=0.88, label="P3 (FLOP + analytic bytes)")
    ax2.axvline(1.0, color="#666666", linestyle=":", linewidth=0.95)
    ax2.set_ylim(-0.85, len(top8) - 0.35)
    ax2.text(1.18, -0.78, "1×", fontsize=7.0, color="#666666", ha="left", va="bottom")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlim(0, 10.8)
    ax2.set_xlabel("Median multiplicative error (LOKF, 4 setups)")
    ax2.set_title("(b) Worst-case FLOP proxy regimes", fontweight="bold", pad=34)
    ax2.grid(True, axis="x", linestyle=":", alpha=0.5)
    # Place legend cleanly above Panel (b) axes, zero bar overlap
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
        fontsize=7.0, handletextpad=0.35, columnspacing=0.8,
    )

    fig.tight_layout(rect=[0.0, 0.0, 0.99, 0.99], w_pad=1.5)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig2_stride_and_regime.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote fig2_stride_and_regime.{pdf,png}")


def make_fig3():
    """Fig 3: Cross-setup transfer — Zero-shot vs Intercept-only calibration (k=3) vs Target LOKF."""
    with open(os.path.join(HERE, "intercept_calibration.json"), encoding="utf-8") as fh:
        cal = json.load(fh)

    short = {"laptop_cpu": "CPU", "a6000_gpu": "A6000-1", "a6000_gpu2": "A6000-2", "gpu_4090": "4090"}
    pairs = cal["pairs"]
    gpu_pairs = [p for p in pairs if p["source"] != "laptop_cpu" and p["target"] != "laptop_cpu"]
    cross_pairs = [p for p in pairs if p["source"] == "laptop_cpu" or p["target"] == "laptop_cpu"]
    ordered = gpu_pairs + cross_pairs

    labels = [f"{short[p['source']]} → {short[p['target']]}" for p in ordered]
    zs_mult = [p["zero_shot"]["medmult"] for p in ordered]
    k3_mult = [p["intercept_k3_fam"]["medmult_median"] for p in ordered]
    lokf_tgt = [cal["within_target_lokf"][p["target"]]["medmult"] for p in ordered]

    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    x = np.arange(len(ordered))
    w = 0.27
    ax.bar(x - w, zs_mult, width=w, color=C_RED, alpha=0.88, label="Zero-shot transfer")
    ax.bar(x, k3_mult, width=w, color=C_AMBER, alpha=0.92, label="Intercept-calibrated ($k$=3 target fam., src slope fixed)")
    ax.bar(x + w, lokf_tgt, width=w, color=C_TEAL, alpha=0.88, label="Within-target P2 LOKF floor")

    # Deeper tint for same-model A6000 replication pairs (survives grayscale print)
    for i, p in enumerate(ordered):
        if {p["source"], p["target"]} == {"a6000_gpu", "a6000_gpu2"}:
            ax.axvspan(i - 0.45, i + 0.45, color="#D4E4F4", alpha=0.65, zorder=0)

    ax.axvline(len(gpu_pairs) - 0.5, color="#777777", linestyle="--", linewidth=0.95)
    ax.text(len(gpu_pairs) / 2 - 0.5, 40.0, "GPU ↔ GPU (shaded: same-model A6000)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#2C3E50")
    ax.text(len(gpu_pairs) + len(cross_pairs) / 2 - 0.5, 40.0, "CPU ↔ GPU (scale shift removed by intercept)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color="#2C3E50")

    ax.set_yscale("log")
    ax.set_ylim(1.0, 68.0)
    ax.set_yticks([1, 2, 3, 5, 10, 20, 30, 50])
    ax.set_yticklabels(["1×", "2×", "3×", "5×", "10×", "20×", "30×", "50×"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("Median multiplicative error")
    ax.set_title("Cross-setup transfer: intercept calibration vs. irreducible FLOP-proxy error (2.5–3.3×)",
                 fontweight="bold", pad=22)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False,
        fontsize=7.3, handletextpad=0.35, columnspacing=1.0,
    )

    fig.tight_layout(rect=[0.0, 0.0, 0.995, 0.99])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig3_transfer_calibration.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote fig3_transfer_calibration.{pdf,png}")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
