"""Access-regime and per-family FLOP-proxy error analysis.

Quantifies where FLOP-only power-law predictors (P2 LOKF) are most unreliable
across the 200 retained configurations (18 families, 4 setups), stratified by:
  1. Arithmetic-intensity (AI) regime: low-AI streaming (AI <= 0.25),
     mid-AI DSP (0.25 < AI <= 4.0), high-AI compute (AI > 4.0).
  2. Per-family median multiplicative error and MAPE across all 4 setups.
  3. Analytic bytes (P3) vs FLOP-only (P2) per regime.

Writes figures/regime_analysis.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "measurements", "raw")
sys.path.insert(0, HERE)
from analyze_extended import fit_pm_ps, fit_pow_ps, load  # noqa: E402
from transfer_experiment import SETUP_FILES  # noqa: E402


def lokf_preds(df):
    out = df.copy()
    p2_pred = np.zeros(len(df))
    p3_pred = np.zeros(len(df))
    for f in sorted(df["family"].unique()):
        mask = (df["family"] == f).to_numpy()
        tr = df[~mask]
        ho = df[mask]
        c2, _ = fit_pow_ps(tr)
        c3, _ = fit_pm_ps(tr)
        x2 = np.column_stack([np.ones(len(ho)), np.log(ho["flops_per_sample"].to_numpy(float))])
        x3 = np.column_stack([
            np.ones(len(ho)),
            np.log(ho["flops_per_sample"].to_numpy(float)),
            np.log(ho["mem_per_sample"].to_numpy(float)),
        ])
        p2_pred[mask] = np.exp(x2 @ c2)
        p3_pred[mask] = np.exp(x3 @ c3)
    out["p2_pred"] = p2_pred
    out["p3_pred"] = p3_pred
    y = out["j_per_sample_median"].to_numpy(float)
    out["p2_ape"] = np.abs(y - p2_pred) / y * 100.0
    out["p3_ape"] = np.abs(y - p3_pred) / y * 100.0
    out["p2_mult"] = np.exp(np.abs(np.log(y) - np.log(p2_pred)))
    out["p3_mult"] = np.exp(np.abs(np.log(y) - np.log(p3_pred)))
    return out


def ai_regime(ai):
    if ai <= 0.25:
        return "low_AI_streaming (<=0.25)"
    if ai <= 4.0:
        return "mid_AI_dsp (0.25-4]"
    return "high_AI_compute (>4)"


def main():
    frames = []
    for setup, fname in SETUP_FILES.items():
        df = load([os.path.join(RAW, fname)])
        df["setup"] = setup
        df = lokf_preds(df)
        df["regime"] = df["ai"].map(ai_regime)
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    summary = {"by_regime_overall": {}, "by_setup_regime": {}, "worst_families_overall": []}
    print("=== P2 vs P3 LOKF Error by AI / Access Regime (all 200 configs) ===")
    for reg in ["low_AI_streaming (<=0.25)", "mid_AI_dsp (0.25-4]", "high_AI_compute (>4)"]:
        sub = all_df[all_df["regime"] == reg]
        rec = {
            "n": int(len(sub)),
            "families": sorted(sub["family"].unique().tolist()),
            "p2_mape": float(sub["p2_ape"].mean()),
            "p2_medmult": float(sub["p2_mult"].median()),
            "p2_p90mult": float(np.percentile(sub["p2_mult"], 90)),
            "p3_mape": float(sub["p3_ape"].mean()),
            "p3_medmult": float(sub["p3_mult"].median()),
        }
        summary["by_regime_overall"][reg] = rec
        print(
            f"  {reg:<28} n={rec['n']:3d} | "
            f"P2 MAPE={rec['p2_mape']:6.1f}%, medMult={rec['p2_medmult']:.2f}x (p90={rec['p2_p90mult']:.1f}x) | "
            f"P3 MAPE={rec['p3_mape']:6.1f}%, medMult={rec['p3_medmult']:.2f}x"
        )

    print("\n=== By Setup x Regime (P2 medMult / MAPE) ===")
    for setup in SETUP_FILES:
        summary["by_setup_regime"][setup] = {}
        line = f"  {setup:<11}: "
        for reg in ["low_AI_streaming (<=0.25)", "mid_AI_dsp (0.25-4]", "high_AI_compute (>4)"]:
            sub = all_df[(all_df["setup"] == setup) & (all_df["regime"] == reg)]
            rec = {
                "n": int(len(sub)),
                "p2_mape": float(sub["p2_ape"].mean()),
                "p2_medmult": float(sub["p2_mult"].median()),
                "p3_mape": float(sub["p3_ape"].mean()),
                "p3_medmult": float(sub["p3_mult"].median()),
            }
            summary["by_setup_regime"][setup][reg] = rec
            short = reg.split("_")[0]
            line += f"{short}={rec['p2_medmult']:.2f}x ({rec['p2_mape']:.0f}%)  "
        print(line)

    print("\n=== Top-8 Worst Kernel Families (median P2 mult error across 4 setups) ===")
    fam_stats = []
    for fam, g in all_df.groupby("family"):
        fam_stats.append({
            "family": fam,
            "n": int(len(g)),
            "median_ai": float(g["ai"].median()),
            "p2_medmult": float(g["p2_mult"].median()),
            "p2_mape": float(g["p2_ape"].mean()),
            "p3_medmult": float(g["p3_mult"].median()),
            "p3_mape": float(g["p3_ape"].mean()),
        })
    fam_stats.sort(key=lambda x: -x["p2_medmult"])
    summary["worst_families_overall"] = fam_stats
    for r in fam_stats[:10]:
        print(
            f"  {r['family']:<10} AI={r['median_ai']:6.2f} | "
            f"P2 medMult={r['p2_medmult']:5.2f}x MAPE={r['p2_mape']:6.1f}% | "
            f"P3 medMult={r['p3_medmult']:5.2f}x MAPE={r['p3_mape']:6.1f}%"
        )

    dst = os.path.join(ROOT, "figures", "regime_analysis.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
