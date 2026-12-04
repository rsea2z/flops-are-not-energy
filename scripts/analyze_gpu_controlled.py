"""Analyze controlled randomized-order GPU sessions, NVML telemetry, and layout optimization.

Computes for each GPU platform (RTX A6000, RTX 4090):
  1. Per-session randomized-order P2 (FLOP-only) LOO MAPE, median mult, log-RMSE, slope b1,
     plus inter-session stability (across seeds 101, 102, 103).
  2. Logged hardware telemetry summary (SM clock, mem clock, temperature, power limit, CV).
  3. Hardware-informed baseline evaluation (LOO across the 14 configs):
       - P2: FLOP-only
       - P3: FLOP + analytic bytes M
       - H1: FLOP + NVML hardware DRAM traffic proxy
       - H2: Hardware-informed (measured runtime + NVML DRAM utilization)
     Plus direct NVML DRAM util % measurements across 6 MB (A6000) vs 72 MB (4090) L2.
  4. Actionable DSP layout optimization summary (12 interleaved rounds: contiguous vs stride-4).

Writes figures/controlled_analysis.json.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CTRL_DIR = os.path.join(ROOT, "measurements", "controlled")


def fit_ols(X, y):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c


def eval_loo(df, feat_fn, y_col="j_per_sample_median"):
    y = df[y_col].to_numpy(float)
    X = feat_fn(df)
    preds = np.zeros(len(df))
    for i in range(len(df)):
        mask = np.ones(len(df), dtype=bool)
        mask[i] = False
        c = fit_ols(X[mask], np.log(y[mask]))
        preds[i] = np.exp(X[i] @ c)
    ape = np.abs(y - preds) / y * 100.0
    log_err = np.log(y) - np.log(preds)
    return {
        "mape": float(np.mean(ape)),
        "medmult": float(np.exp(np.median(np.abs(log_err)))),
        "logrmse": float(np.sqrt(np.mean(log_err ** 2))),
    }


def boot_ci(vals, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    med = float(np.median(arr))
    boots = np.median(rng.choice(arr, size=(n_boot, len(arr)), replace=True), axis=1)
    return med, [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def analyze_platform(plat):
    sum_csv = os.path.join(CTRL_DIR, f"controlled_summary_{plat}.csv")
    opt_csv = os.path.join(CTRL_DIR, f"layout_opt_{plat}.csv")
    if not os.path.exists(sum_csv):
        return None

    df = pd.read_csv(sum_csv)
    df = df[df["j_per_sample_median"] > 0].copy()

    # Per-session randomized-order stability
    sess_stats = []
    for sess, g in df.groupby("session"):
        g = g.reset_index(drop=True)
        X_p2 = np.column_stack([np.ones(len(g)), np.log(g["flops_per_sample"].to_numpy(float))])
        c_p2 = fit_ols(X_p2, np.log(g["j_per_sample_median"].to_numpy(float)))
        m_p2 = eval_loo(g, lambda d: np.column_stack([np.ones(len(d)), np.log(d["flops_per_sample"].to_numpy(float))]))
        m_p3 = eval_loo(g, lambda d: np.column_stack([
            np.ones(len(d)),
            np.log(d["flops_per_sample"].to_numpy(float)),
            np.log(d["mem_per_sample"].to_numpy(float)),
        ]))
        # Hardware-informed baseline using NVML measured DRAM traffic proxy (with small epsilon for 0% L2-resident kernels)
        m_hw_dram = eval_loo(g, lambda d: np.column_stack([
            np.ones(len(d)),
            np.log(d["flops_per_sample"].to_numpy(float)),
            np.log(d["hw_dram_bytes_per_sample_median"].to_numpy(float) + 1e-12),
        ]))
        # Hardware-informed runtime + NVML DRAM util baseline (pre-power telemetry)
        m_hw_time_dram = eval_loo(g, lambda d: np.column_stack([
            np.ones(len(d)),
            np.log(d["sec_per_sample_median"].to_numpy(float)),
            d["mem_util_pct_median"].to_numpy(float) / 100.0,
        ]))
        sess_stats.append({
            "session": int(sess),
            "n_configs": int(len(g)),
            "median_cv_pct": float(g["j_cv"].median() * 100.0),
            "sm_clock_range_mhz": [float(g["sm_clock_mhz_median"].min()), float(g["sm_clock_mhz_median"].max())],
            "mem_clock_median_mhz": float(g["mem_clock_mhz_median"].median()),
            "temp_range_c": [float(g["temp_c_median"].min()), float(g["temp_c_median"].max())],
            "power_limit_w": float(g["power_limit_w"].iloc[0]),
            "p2_slope": float(c_p2[1]),
            "p2_loo": m_p2,
            "p3_loo": m_p3,
            "hw_dram_loo": m_hw_dram,
            "hw_time_dram_loo": m_hw_time_dram,
        })

    # Pooled median across the 3 randomized sessions per kernel
    pooled = df.groupby("kernel", as_index=False).agg({
        "flops_per_sample": "first",
        "mem_per_sample": "first",
        "ai": "first",
        "j_per_sample_median": "median",
        "j_cv": "median",
        "sec_per_sample_median": "median",
        "mem_util_pct_median": "median",
        "gpu_util_pct_median": "median",
        "hw_dram_bytes_per_sample_median": "median",
        "sm_clock_mhz_median": "median",
        "temp_c_median": "median",
    })
    pooled_p2 = eval_loo(pooled, lambda d: np.column_stack([np.ones(len(d)), np.log(d["flops_per_sample"].to_numpy(float))]))
    pooled_p3 = eval_loo(pooled, lambda d: np.column_stack([
        np.ones(len(d)),
        np.log(d["flops_per_sample"].to_numpy(float)),
        np.log(d["mem_per_sample"].to_numpy(float)),
    ]))
    pooled_hw_dram = eval_loo(pooled, lambda d: np.column_stack([
        np.ones(len(d)),
        np.log(d["flops_per_sample"].to_numpy(float)),
        np.log(d["hw_dram_bytes_per_sample_median"].to_numpy(float) + 1e-12),
    ]))
    pooled_hw_time_dram = eval_loo(pooled, lambda d: np.column_stack([
        np.ones(len(d)),
        np.log(d["sec_per_sample_median"].to_numpy(float)),
        d["mem_util_pct_median"].to_numpy(float) / 100.0,
    ]))

    # Session-to-session energy ratio stability per kernel
    piv = df.pivot(index="kernel", columns="session", values="j_per_sample_median")
    inter_cv = float((piv.std(axis=1) / piv.mean(axis=1)).median() * 100.0) if piv.shape[1] >= 2 else None

    opt_summary = None
    if os.path.exists(opt_csv):
        odf = pd.read_csv(opt_csv)
        ratio_med, ratio_ci = boot_ci(odf["energy_ratio_strided_over_contig"])
        save_med, save_ci = boot_ci(odf["energy_saving_pct"])
        opt_summary = {
            "rounds": int(len(odf)),
            "n_elements": int(odf["n"].iloc[0]),
            "max_rel_output_diff": float(odf["rel_output_diff"].max()),
            "ratio_strided_over_contig_median": ratio_med,
            "ratio_ci95": ratio_ci,
            "energy_saving_pct_median": save_med,
            "energy_saving_pct_ci95": save_ci,
            "all_rounds_gt_1": bool((odf["energy_ratio_strided_over_contig"] > 1.0).all()),
            "contig_dram_util_median": float(odf["contiguous_mem_util_pct"].median()),
            "strided_dram_util_median": float(odf["strided_4_mem_util_pct"].median()),
        }

    dram_table = pooled[["kernel", "ai", "mem_util_pct_median", "gpu_util_pct_median", "j_per_sample_median"]].sort_values("mem_util_pct_median", ascending=False).to_dict(orient="records")

    return {
        "platform": plat,
        "sessions": sess_stats,
        "inter_session_median_cv_pct": inter_cv,
        "pooled_3sess_models_loo": {
            "P2_flop_only": pooled_p2,
            "P3_flop_plus_analytic_bytes": pooled_p3,
            "H1_flop_plus_nvml_dram_bytes": pooled_hw_dram,
            "H2_nvml_runtime_plus_dram_util": pooled_hw_time_dram,
        },
        "kernel_dram_telemetry": dram_table,
        "actionable_layout_opt": opt_summary,
    }


def main():
    out = {}
    for plat in ("a6000_gpu", "gpu_4090"):
        res = analyze_platform(plat)
        if res is not None:
            out[plat] = res
            print(f"\n================ {plat} ================")
            for s in res["sessions"]:
                print(
                    f"  Session {s['session']}: CV={s['median_cv_pct']:.1f}%, "
                    f"SM={s['sm_clock_range_mhz'][0]:.0f}-{s['sm_clock_range_mhz'][1]:.0f}MHz, "
                    f"T={s['temp_range_c'][0]:.0f}-{s['temp_range_c'][1]:.0f}C, "
                    f"P2 LOO={s['p2_loo']['mape']:.1f}% ({s['p2_loo']['medmult']:.2f}x, b1={s['p2_slope']:.2f}) | "
                    f"H2(time+DRAM)={s['hw_time_dram_loo']['mape']:.1f}% ({s['hw_time_dram_loo']['medmult']:.2f}x)"
                )
            pm = res["pooled_3sess_models_loo"]
            print(
                f"  POOLED (3 sess, inter-sess CV={res['inter_session_median_cv_pct']:.1f}%): "
                f"P2={pm['P2_flop_only']['mape']:.1f}% ({pm['P2_flop_only']['medmult']:.2f}x) | "
                f"P3={pm['P3_flop_plus_analytic_bytes']['mape']:.1f}% ({pm['P3_flop_plus_analytic_bytes']['medmult']:.2f}x) | "
                f"H1(+DRAM)={pm['H1_flop_plus_nvml_dram_bytes']['mape']:.1f}% ({pm['H1_flop_plus_nvml_dram_bytes']['medmult']:.2f}x) | "
                f"H2(time+DRAM)={pm['H2_nvml_runtime_plus_dram_util']['mape']:.1f}% ({pm['H2_nvml_runtime_plus_dram_util']['medmult']:.2f}x)"
            )
            if res["actionable_layout_opt"]:
                o = res["actionable_layout_opt"]
                print(
                    f"  LAYOUT OPT (12 interleaved rounds): ratio={o['ratio_strided_over_contig_median']:.2f}x "
                    f"CI {o['ratio_ci95']}, energy saving={o['energy_saving_pct_median']:.1f}%, "
                    f"all>1={o['all_rounds_gt_1']}, rel_diff={o['max_rel_output_diff']:.2e}"
                )

    dst = os.path.join(ROOT, "figures", "controlled_analysis.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
