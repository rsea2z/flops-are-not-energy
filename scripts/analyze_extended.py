"""Extended analysis for the enlarged DSP kernel benchmark.

Adds, on top of the standard P1-P4 / LOO / LOKF table:
  1. Family-cluster bootstrap for the P2-vs-P3 LOO MAPE difference.
  2. Leave-one-kernel-family-out on the enlarged family set.
  3. Nested-CV interaction model: does the memory term help more in a low-AI
     stratum, with a bootstrap CI on the estimated AI threshold.
  4. Interleaved layout experiment: round-paired ratio + signed-rank test.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import analyze as A

FAM = {
    "fft": "fft", "fir": "fir", "corr": "corr", "beamform": "beam",
    "beamform_T": "beam", "sparse": "sparse", "conv1d": "conv1d",
    "dot": "dot", "dot_strided": "dot", "matmul": "matmul", "matvec": "matvec",
    "dct": "dct", "stft": "stft", "medfilt": "medfilt", "vadd": "vadd",
    "reduce": "reduce", "cumsum": "cumsum", "sort": "sort", "conv2d": "conv2d",
    "polyval": "polyval",
}


def load(platform_files):
    frames = []
    for f in platform_files:
        if os.path.exists(f):
            frames.append(pd.read_csv(f))
    if not frames:
        raise FileNotFoundError(platform_files)
    df = pd.concat(frames, ignore_index=True)
    dedupe_cols = [c for c in ("platform", "kernel", "n", "channels", "taps", "lag", "stride", "kern", "batch", "frame", "hop", "deg") if c in df.columns]
    df = df.drop_duplicates(subset=dedupe_cols, keep="first").reset_index(drop=True)
    df = df[df["j_per_sample_median"] > 0].copy()
    df["mem_per_sample"] = df["mem_bytes"] / df["samples_per_iter"]
    df["flops_per_sample"] = df["flops"] / df["samples_per_iter"]
    df["ai"] = df["flops_per_sample"] / df["mem_per_sample"]
    df["family"] = df["kernel"].map(FAM)
    return df


def fit_lin_ps(g):
    x = g["flops_per_sample"].to_numpy(float)
    y = g["j_per_sample_median"].to_numpy(float)
    a = np.sum(x * y) / np.sum(x * x)
    return a, a * x


def fit_pow_ps(g):
    x = g["flops_per_sample"].to_numpy(float)
    y = g["j_per_sample_median"].to_numpy(float)
    X = np.vstack([np.ones_like(x), np.log(x)]).T
    c, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    return c, np.exp(X @ c)


def fit_mem_ps(g):
    x = g["mem_per_sample"].to_numpy(float)
    y = g["j_per_sample_median"].to_numpy(float)
    X = np.vstack([np.ones_like(x), np.log(x)]).T
    c, *_ = np.linalg.lstsq(X, np.log(y), rcond=None)
    return c, np.exp(X @ c)


def fit_pm_ps(g):
    y = np.log(g["j_per_sample_median"].to_numpy(float))
    x = g[["flops_per_sample", "mem_per_sample"]].to_numpy(float)
    X = np.hstack([np.ones((len(g), 1)), np.log(x)])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c, np.exp(X @ c)


def mape(y, p):
    return A.mape(y, p)


def loo_mape(g, fitter, cols, linear=False):
    errs = []
    for i in range(len(g)):
        tr = g.drop(index=g.index[i])
        row = g.iloc[[i]]
        if linear:
            a = np.sum(tr["flops_per_sample"] * tr["j_per_sample_median"]) / np.sum(tr["flops_per_sample"] ** 2)
            p = a * row["flops_per_sample"].iloc[0]
        else:
            c, _ = fitter(tr)
            X = np.hstack([np.ones((1, 1)), np.log(row[cols].to_numpy(float))])
            p = float(np.exp(X @ c)[0])
        y = float(row["j_per_sample_median"].iloc[0])
        errs.append(abs(y - p) / y)
    return np.mean(errs) * 100


def loo_logrmse(g, fitter, cols, linear=False):
    errs = []
    for i in range(len(g)):
        tr = g.drop(index=g.index[i])
        row = g.iloc[[i]]
        if linear:
            a = np.sum(tr["flops_per_sample"] * tr["j_per_sample_median"]) / np.sum(tr["flops_per_sample"] ** 2)
            p = a * row["flops_per_sample"].iloc[0]
        else:
            c, _ = fitter(tr)
            X = np.hstack([np.ones((1, 1)), np.log(row[cols].to_numpy(float))])
            p = float(np.exp(X @ c)[0])
        y = float(row["j_per_sample_median"].iloc[0])
        errs.append((np.log(y) - np.log(p)) ** 2)
    return float(np.sqrt(np.mean(errs)))


def lokf_logrmse(g, fitter, cols):
    errs = []
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        c, _ = fitter(tr)
        X = np.hstack([np.ones((len(te), 1)), np.log(te[cols].to_numpy(float))])
        p = np.exp(X @ c)
        errs.extend((np.log(te["j_per_sample_median"].to_numpy()) - np.log(p)) ** 2)
    return float(np.sqrt(np.mean(errs)))


def lokf_mape(g, fitter, cols):
    errs = []
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        c, _ = fitter(tr)
        X = np.hstack([np.ones((len(te), 1)), np.log(te[cols].to_numpy(float))])
        p = np.exp(X @ c)
        errs.extend(np.abs(te["j_per_sample_median"].to_numpy() - p) / te["j_per_sample_median"].to_numpy())
    return np.mean(errs) * 100


def lokf_lin(g):
    errs = []
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        a = np.sum(tr["flops_per_sample"] * tr["j_per_sample_median"]) / np.sum(tr["flops_per_sample"] ** 2)
        p = a * te["flops_per_sample"].to_numpy(float)
        errs.extend(np.abs(te["j_per_sample_median"].to_numpy() - p) / te["j_per_sample_median"].to_numpy())
    return np.mean(errs) * 100


def family_cluster_bootstrap_loo_diff(g, n_boot=2000, seed=7):
    """Resample kernel FAMILIES with replacement; within each replicate, refit both
    models and compute LOO MAPE difference on the resampled family set."""
    rng = np.random.default_rng(seed)
    fams = g["family"].unique()
    diffs = []
    for _ in range(n_boot):
        picked = rng.choice(fams, len(fams), replace=True)
        sub = pd.concat([g[g["family"] == f] for f in picked], ignore_index=True)
        try:
            l2 = loo_mape(sub, fit_pow_ps, ["flops_per_sample"])
            l3 = loo_mape(sub, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
            diffs.append(l2 - l3)
        except Exception:
            continue
    return np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def family_nested_cv_interaction(g):
    """FAMILY-nested CV for the AI-threshold interaction model:
    log E ~ log F + log M + I(low AI) + I(low AI)*log M.
    Outer folds are leave-one-family-out; the threshold is chosen inside the training
    families by INNER leave-one-family-out (never configuration LOO), so sibling
    configurations of an inner held-out family never appear in its training set.
    Returns held-out MAPE, median/90th-percentile APE, and per-family error dicts for
    the interaction model and the plain P3 baseline."""
    errs_inter = []
    errs_p3 = []
    fam_inter = {}
    fam_p3 = {}
    for fam in g["family"].unique():
        tr = g[g["family"] != fam]
        te = g[g["family"] == fam]
        # threshold selection inside training families by INNER family LOO
        ai_tr = np.log(tr["ai"].to_numpy(float))
        grid = np.percentile(ai_tr, np.linspace(20, 80, 13))
        best_tau, best_err = None, np.inf
        for tau in grid:
            errs = []
            for ifam in tr["family"].unique():
                itr = tr[tr["family"] != ifam]
                ite = tr[tr["family"] == ifam]
                low = (np.log(itr["ai"].to_numpy(float)) <= tau).astype(float)
                y = np.log(itr["j_per_sample_median"].to_numpy(float))
                X = np.vstack([
                    np.ones(len(itr)),
                    np.log(itr["flops_per_sample"]),
                    np.log(itr["mem_per_sample"]),
                    low,
                    low * np.log(itr["mem_per_sample"]),
                ]).T
                c, *_ = np.linalg.lstsq(X, y, rcond=None)
                lowi = (np.log(ite["ai"].to_numpy(float)) <= tau).astype(float)
                Xo = np.vstack([
                    np.ones(len(ite)),
                    np.log(ite["flops_per_sample"]),
                    np.log(ite["mem_per_sample"]),
                    lowi,
                    lowi * np.log(ite["mem_per_sample"]),
                ]).T
                p = np.exp(Xo @ c)
                errs.extend(np.abs(ite["j_per_sample_median"].to_numpy() - p) / ite["j_per_sample_median"].to_numpy())
            e = np.mean(errs)
            if e < best_err:
                best_err, best_tau = e, tau
        # fit interaction model on all training families with best_tau, predict held-out family
        low_tr = (np.log(tr["ai"].to_numpy(float)) <= best_tau).astype(float)
        ytr = np.log(tr["j_per_sample_median"].to_numpy(float))
        Xtr = np.vstack([
            np.ones(len(tr)),
            np.log(tr["flops_per_sample"]),
            np.log(tr["mem_per_sample"]),
            low_tr,
            low_tr * np.log(tr["mem_per_sample"]),
        ]).T
        c, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
        low_te = (np.log(te["ai"].to_numpy(float)) <= best_tau).astype(float)
        Xte = np.vstack([
            np.ones(len(te)),
            np.log(te["flops_per_sample"]),
            np.log(te["mem_per_sample"]),
            low_te,
            low_te * np.log(te["mem_per_sample"]),
        ]).T
        p_inter = np.exp(Xte @ c)
        errs_inter.extend(np.abs(te["j_per_sample_median"].to_numpy() - p_inter) / te["j_per_sample_median"].to_numpy())
        fam_inter[fam] = np.abs(te["j_per_sample_median"].to_numpy() - p_inter) / te["j_per_sample_median"].to_numpy()
        # plain P3 baseline (fit on train, predict test)
        c3, _ = fit_pm_ps(tr)
        X3 = np.hstack([np.ones((len(te), 1)), np.log(te[["flops_per_sample", "mem_per_sample"]].to_numpy(float))])
        p3 = np.exp(X3 @ c3)
        errs_p3.extend(np.abs(te["j_per_sample_median"].to_numpy() - p3) / te["j_per_sample_median"].to_numpy())
        fam_p3[fam] = np.abs(te["j_per_sample_median"].to_numpy() - p3) / te["j_per_sample_median"].to_numpy()
    inter = np.array(errs_inter)
    p3v = np.array(errs_p3)
    return (np.mean(inter) * 100, np.mean(p3v) * 100,
            np.median(inter) * 100, np.percentile(inter, 90) * 100,
            np.median(p3v) * 100, np.percentile(p3v, 90) * 100,
            fam_inter, fam_p3)


def family_bootstrap_interaction_diff(fam_inter, fam_p3, n_boot=2000, seed=7):
    """Paired family-level bootstrap over per-family out-of-fold APE means for the
    interaction-minus-P3 held-out difference (in percentage points)."""
    rng = np.random.default_rng(seed)
    fams = list(fam_inter.keys())
    diffs = []
    for _ in range(n_boot):
        picked = rng.choice(fams, len(fams), replace=True)
        d = sum(np.mean(fam_inter[f]) - np.mean(fam_p3[f]) for f in picked)
        diffs.append(d / len(picked) * 100)
    return np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def bootstrap_ai_threshold(g, n_boot=500, seed=7):
    """Bootstrap CI for the AI threshold minimizing pooled in-sample MAPE of the
    two-stratum interaction model."""
    rng = np.random.default_rng(seed)
    taus = []
    ai_log = np.log(g["ai"].to_numpy(float))
    grid = np.percentile(ai_log, np.linspace(15, 85, 15))
    for _ in range(n_boot):
        sub = g.iloc[rng.integers(0, len(g), len(g))]
        best_tau, best_err = None, np.inf
        ai_s = np.log(sub["ai"].to_numpy(float))
        for tau in grid:
            low = (ai_s <= tau).astype(float)
            y = np.log(sub["j_per_sample_median"].to_numpy(float))
            X = np.vstack([
                np.ones(len(sub)),
                np.log(sub["flops_per_sample"]),
                np.log(sub["mem_per_sample"]),
                low,
                low * np.log(sub["mem_per_sample"]),
            ]).T
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            p = np.exp(X @ c)
            e = mape(sub["j_per_sample_median"], p)
            if e < best_err:
                best_err, best_tau = e, tau
        if best_tau is not None:
            taus.append(np.exp(best_tau))
    return float(np.median(taus)), float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default="figures/predictor_summary_extended.csv")
    args = ap.parse_args()
    df = load(args.files)
    rows = []
    for plat, g in df.groupby("platform"):
        n = len(g)
        nfam = g["family"].nunique()
        a1, p1 = fit_lin_ps(g)
        c2, p2 = fit_pow_ps(g)
        c3, p3 = fit_pm_ps(g)
        c4, p4 = fit_mem_ps(g)
        l1 = loo_mape(g, None, None, linear=True)
        l2 = loo_mape(g, fit_pow_ps, ["flops_per_sample"])
        l3 = loo_mape(g, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        l4 = loo_mape(g, fit_mem_ps, ["mem_per_sample"])
        k1 = lokf_lin(g)
        k2 = lokf_mape(g, fit_pow_ps, ["flops_per_sample"])
        k3 = lokf_mape(g, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        k4 = lokf_mape(g, fit_mem_ps, ["mem_per_sample"])
        r1 = loo_logrmse(g, None, None, linear=True)
        r2 = loo_logrmse(g, fit_pow_ps, ["flops_per_sample"])
        r3 = loo_logrmse(g, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        r4 = loo_logrmse(g, fit_mem_ps, ["mem_per_sample"])
        q2 = lokf_logrmse(g, fit_pow_ps, ["flops_per_sample"])
        q3 = lokf_logrmse(g, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        fam_lo, fam_hi = family_cluster_bootstrap_loo_diff(g)
        (inter_err, p3_err, inter_med, inter_p90, p3_med, p3_p90,
         fam_inter, fam_p3) = family_nested_cv_interaction(g)
        int_lo, int_hi = family_bootstrap_interaction_diff(fam_inter, fam_p3)
        tau_med, tau_lo, tau_hi = bootstrap_ai_threshold(g)
        # AI stratification (median split, in-sample)
        med = g["ai"].median()
        low = g[g["ai"] <= med]
        high = g[g["ai"] > med]
        _, lp = fit_pow_ps(low)
        _, lm = fit_pm_ps(low)
        _, hp = fit_pow_ps(high)
        _, hm = fit_pm_ps(high)
        rows.append({
            "platform": plat, "n": n, "families": nfam,
            "p1_in": mape(g["j_per_sample_median"], p1), "p2_in": mape(g["j_per_sample_median"], p2),
            "p3_in": mape(g["j_per_sample_median"], p3), "p4_in": mape(g["j_per_sample_median"], p4),
            "p1_loo": l1, "p1_lokf": k1, "p2_loo": l2, "p3_loo": l3, "p4_loo": l4,
            "p2_lokf": k2, "p3_lokf": k3, "p4_lokf": k4,
            "p1_loo_logrmse": r1, "p2_loo_logrmse": r2, "p3_loo_logrmse": r3, "p4_loo_logrmse": r4,
            "p2_lokf_logrmse": q2, "p3_lokf_logrmse": q3,
            "p2_exp": c2[1], "p3_b1": c3[1], "p3_b2": c3[2],
            "fam_boot_loo_low": fam_lo, "fam_boot_loo_high": fam_hi,
            "nested_inter_mape": inter_err, "nested_p3_mape": p3_err,
            "inter_med_ape": inter_med, "inter_p90_ape": inter_p90,
            "p3_med_ape": p3_med, "p3_p90_ape": p3_p90,
            "inter_boot_low": int_lo, "inter_boot_high": int_hi,
            "tau_med": tau_med, "tau_lo": tau_lo, "tau_hi": tau_hi,
            "ai_med": med, "low_n": len(low), "high_n": len(high),
            "low_p2": mape(low["j_per_sample_median"], lp), "low_p3": mape(low["j_per_sample_median"], lm),
            "high_p2": mape(high["j_per_sample_median"], hp), "high_p3": mape(high["j_per_sample_median"], hm),
        })
        print(f"\n==== {plat}: n={n}, families={nfam} ====")
        print(f"  P1 in={mape(g['j_per_sample_median'],p1):.1f} LOO={l1:.1f} LOKF={k1:.1f}")
        print(f"  P2 in={mape(g['j_per_sample_median'],p2):.1f} LOO={l2:.1f} LOKF={k2:.1f} exp={c2[1]:.3f}")
        print(f"  P3 in={mape(g['j_per_sample_median'],p3):.1f} LOO={l3:.1f} LOKF={k3:.1f} b1={c3[1]:.3f} b2={c3[2]:.3f}")
        print(f"  P4 in={mape(g['j_per_sample_median'],p4):.1f} LOO={l4:.1f} LOKF={k4:.1f}")
        print(f"  family-cluster bootstrap LOO CI (P2-P3): [{fam_lo:.1f}, {fam_hi:.1f}]")
        print(f"  FAMILY-nested CV interaction MAPE={inter_err:.1f} vs P3={p3_err:.1f} "
              f"(median APE {inter_med:.1f}/{p3_med:.1f}; p90 {inter_p90:.1f}/{p3_p90:.1f})")
        print(f"  interaction-minus-P3 family bootstrap CI: [{int_lo:.1f}, {int_hi:.1f}]")
        print(f"  LOO log-RMSE: P1={r1:.2f} P2={r2:.2f} P3={r3:.2f} P4={r4:.2f}; LOKF log-RMSE P2={q2:.2f} P3={q3:.2f}")
        print(f"  AI threshold median={tau_med:.2f} CI=[{tau_lo:.2f}, {tau_hi:.2f}]")
        print(f"  AI split med={med:.2f}: low P2={mape(low['j_per_sample_median'],lp):.1f}->P3={mape(low['j_per_sample_median'],lm):.1f}; "
              f"high P2={mape(high['j_per_sample_median'],hp):.1f}->P3={mape(high['j_per_sample_median'],hm):.1f}")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
