"""Fit FLOP proxy vs memory-feature predictor; report MAPE/RMSE; plots."""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd


def mape(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = y > 0
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100.0)


def loo_mape(df, fitter, predictor):
    """Leave-one-out MAPE: fit on n-1 rows, predict the held-out row from coefficients."""
    errs = []
    y = df["j_per_sample_median"].to_numpy(float)
    for i in range(len(df)):
        tr = df.drop(index=df.index[i])
        try:
            coef, _ = fitter(tr)
            pi = predictor(df.iloc[[i]], coef)[0]
        except Exception:
            continue
        if y[i] > 0:
            errs.append(abs(y[i] - pi) / y[i])
    return float(np.mean(errs) * 100.0) if errs else float("nan")


def pred_flop_linear(df, coef):
    return coef[0] * df["flops"].to_numpy(float)


def pred_flop_power(df, coef):
    return np.exp(coef[0]) * df["flops"].to_numpy(float) ** coef[1]


def pred_power_mem(df, coef):
    x = df[["flops_per_sample", "mem_per_sample"]].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(x)])
    return np.exp(X @ coef)


def pred_mem3(df, coef):
    x = df[["mem_per_sample", "cache_ratio", "scale"]].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(x[:, 0:1]), x[:, 1:2], np.log(x[:, 2:3])])
    return np.exp(X @ coef)


def pred_ai3(df, coef):
    ai = (df["flops_per_sample"] / df["mem_per_sample"]).to_numpy(float)
    scale = df["scale"].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(ai[:, None]), df[["cache_ratio"]].to_numpy(float), np.log(scale[:, None])])
    return np.exp(X @ coef)


def bootstrap_mape_diff(df, fitter_a, fitter_b, n_boot=500, seed=7):
    """Bootstrap (resample rows) CI for MAPE difference fitter_a - fitter_b (negative => a better)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        sub = df.iloc[idx]
        try:
            _, pa = fitter_a(sub)
            _, pb = fitter_b(sub)
            ma = mape(sub["j_per_sample_median"], pa)
            mb = mape(sub["j_per_sample_median"], pb)
            diffs.append(ma - mb)
        except Exception:
            continue
    if not diffs:
        return float("nan"), float("nan")
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def fit_flop_linear(df):
    # y = a * flops
    x = df["flops"].to_numpy(float)
    y = df["j_per_sample_median"].to_numpy(float)
    a = np.sum(x * y) / np.sum(x * x)
    return a, a * x


def fit_flop_power(df):
    x = df["flops"].to_numpy(float)
    y = df["j_per_sample_median"].to_numpy(float)
    mask = (x > 0) & (y > 0)
    lx, ly = np.log(x[mask]), np.log(y[mask])
    A = np.vstack([np.ones_like(lx), lx]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = np.exp(coef[0]) * x**coef[1]
    return coef, pred


def fit_power_mem(df):
    """log E ~ b0 + b1*log flops + b2*log mem_per_sample"""
    y = df["j_per_sample_median"].to_numpy(float)
    x = df[["flops_per_sample", "mem_per_sample"]].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(x)])
    ly = np.log(y)
    coef, *_ = np.linalg.lstsq(X, ly, rcond=None)
    return coef, np.exp(X @ coef)


def fit_mem_model(df):
    """log E ~ b0 + b1*log mem_per_sample + b2*cache_ratio + b3*log scale"""
    y = df["j_per_sample_median"].to_numpy(float)
    x = df[["mem_per_sample", "cache_ratio", "scale"]].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(x[:, 0:1]), x[:, 1:2], np.log(x[:, 2:3])])
    ly = np.log(y)
    coef, *_ = np.linalg.lstsq(X, ly, rcond=None)
    pred = np.exp(X @ coef)
    return coef, pred


def fit_ai_model(df):
    """log E ~ b0 + b1*log(AI) + b2*cache_ratio + b3*log scale, AI = flops/mem"""
    y = df["j_per_sample_median"].to_numpy(float)
    ai = (df["flops_per_sample"] / df["mem_per_sample"]).to_numpy(float)
    scale = df["scale"].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(ai[:, None]), df[["cache_ratio"]].to_numpy(float), np.log(scale[:, None])])
    ly = np.log(y)
    coef, *_ = np.linalg.lstsq(X, ly, rcond=None)
    return coef, np.exp(X @ coef)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=["measurements/raw/*.csv"])
    ap.add_argument("--figdir", default="figures")
    args = ap.parse_args()

    files = []
    for pat in args.inputs:
        files += glob.glob(pat)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    dedupe_cols = [c for c in ("platform", "kernel", "n", "channels", "taps", "lag", "stride", "kern", "batch") if c in df.columns]
    df = df.drop_duplicates(subset=dedupe_cols, keep="first").reset_index(drop=True)
    df = df[df["j_per_sample_median"] > 0].copy()
    if "mem_per_sample" not in df.columns:
        df["mem_per_sample"] = df["mem_bytes"] / df["samples_per_iter"]
    if "flops_per_sample" not in df.columns:
        df["flops_per_sample"] = df["flops"] / df["samples_per_iter"]

    def _cv(vals_str):
        try:
            v = np.array([float(x) for x in str(vals_str).split(";") if x])
        except Exception:
            return float("nan")
        if len(v) < 2 or v.mean() == 0:
            return float("nan")
        return float(np.std(v) / np.abs(v.mean()) * 100.0)

    df["cv_pct"] = df["j_per_sample_all"].map(_cv)
    os.makedirs(args.figdir, exist_ok=True)

    summary = []
    for platform, g in df.groupby("platform"):
        a_lin, pred_lin = fit_flop_linear(g)
        coef_pow, pred_pow = fit_flop_power(g)
        coef_pm, pred_pm = fit_power_mem(g)
        coef_mem, pred_mem = fit_mem_model(g)
        coef_ai, pred_ai = fit_ai_model(g)
        loo_lin = loo_mape(g, fit_flop_linear, pred_flop_linear)
        loo_pow = loo_mape(g, fit_flop_power, pred_flop_power)
        loo_pm = loo_mape(g, fit_power_mem, pred_power_mem)
        loo_mem = loo_mape(g, fit_mem_model, pred_mem3)
        loo_ai = loo_mape(g, fit_ai_model, pred_ai3)
        boot_lo, boot_hi = bootstrap_mape_diff(g, fit_flop_power, fit_power_mem)
        row = {
            "platform": platform,
            "n_points": len(g),
            "flop_linear_mape": mape(g["j_per_sample_median"], pred_lin),
            "flop_power_mape": mape(g["j_per_sample_median"], pred_pow),
            "power_mem_mape": mape(g["j_per_sample_median"], pred_pm),
            "mem3_mape": mape(g["j_per_sample_median"], pred_mem),
            "ai3_mape": mape(g["j_per_sample_median"], pred_ai),
            "loo_flop_linear": loo_lin,
            "loo_flop_power": loo_pow,
            "loo_power_mem": loo_pm,
            "loo_mem3": loo_mem,
            "loo_ai3": loo_ai,
            "boot_power_minus_mem_low": boot_lo,
            "boot_power_minus_mem_high": boot_hi,
            "flop_power_exponent": float(coef_pow[1]),
        }
        row["median_cv_pct"] = float(g["cv_pct"].median())
        row["n_unreliable_cv_gt_100"] = int((g["cv_pct"] > 100).sum())
        summary.append(row)
        print(row)

    # Layout sensitivity: same FLOPs, different memory layout
    print("\n--- Layout sensitivity (same FLOPs, different layout) ---")
    for platform, g in df.groupby("platform"):
        for pair, num, den in [
            ("dot_strided/dot", "dot_strided", "dot"),
            ("beamform_T/beamform", "beamform_T", "beamform"),
        ]:
            a = g[g["kernel"] == num]
            b = g[g["kernel"] == den]
            if len(a) and len(b):
                ra = a.sort_values("scale")["j_per_sample_median"].to_numpy()
                rb = b.sort_values("scale")["j_per_sample_median"].to_numpy()
                if len(ra) == len(rb) and len(ra):
                    rr = ra / rb
                    print(f"{platform} {pair}: ratios={np.round(rr, 2).tolist()} median={np.median(rr):.2f}")

    # Arithmetic-intensity boundary: where does FLOP proxy fail?
    print("\n--- Arithmetic-intensity boundary (median split) ---")
    for platform, g in df.groupby("platform"):
        ai = g["flops_per_sample"] / g["mem_per_sample"]
        g = g.assign(ai=ai)
        med = g["ai"].median()
        for label, sub in [("low_AI", g[g["ai"] <= med]), ("high_AI", g[g["ai"] > med])]:
            if len(sub) < 4:
                print(f"{platform} {label}: n={len(sub)} (skip)")
                continue
            _, pp = fit_flop_power(sub)
            _, pm = fit_power_mem(sub)
            print(f"{platform} {label}: n={len(sub)} FLOP-power MAPE {mape(sub['j_per_sample_median'], pp):.1f}% | "
                  f"FLOP+mem {mape(sub['j_per_sample_median'], pm):.1f}%")

    # cross-platform: train on one, test on another
    platforms = list(df["platform"].unique())
    for tr in platforms:
        for te in platforms:
            if tr == te:
                continue
            gtr = df[df["platform"] == tr]
            gte = df[df["platform"] == te]
            coef, _ = fit_mem_model(gtr)
            raw = _predict_mem(gte, coef)
            cal = np.median(gte["j_per_sample_median"] / raw)
            calib = raw * cal
            print(f"cross {tr}->{te}: raw MAPE {mape(gte['j_per_sample_median'], raw):.1f}%, "
                  f"calibrated MAPE {mape(gte['j_per_sample_median'], calib):.1f}%")

    # plots (small, always valid)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for platform, g in df.groupby("platform"):
            axes[0].loglog(g["flops"], g["j_per_sample_median"], "o", label=platform)
            axes[1].loglog(g["mem_bytes"], g["j_per_sample_median"], "s", label=platform)
        axes[0].set_xlabel("FLOPs"); axes[0].set_ylabel("J / sample"); axes[0].legend()
        axes[0].set_title("FLOPs vs measured energy")
        axes[1].set_xlabel("memory bytes (analytic)"); axes[1].set_title("Memory bytes vs measured energy")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "flop_vs_mem_energy.png"), dpi=150)
        print("saved figures/flop_vs_mem_energy.png")
    except Exception as exc:
        print("plot failed:", exc)

    out = "refine-logs/PREDICTOR_SUMMARY.csv"
    pd.DataFrame(summary).to_csv(out, index=False)
    print("wrote", out)


def _predict_mem(df, coef):
    x = df[["mem_per_sample", "cache_ratio", "scale"]].to_numpy(float)
    X = np.hstack([np.ones((len(df), 1)), np.log(x[:, 0:1]), x[:, 1:2], np.log(x[:, 2:3])])
    return np.exp(X @ coef)


if __name__ == "__main__":
    main()
