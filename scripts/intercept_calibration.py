"""Intercept-only target calibration experiment across the four benchmark setups.

For each (source S, target T) pair on the matched 37-configuration (17-family) set:
  - Holds the source P2 FLOP exponent b1^(S) fixed (fitted on source S).
  - Estimates ONLY the target intercept b0^(T) from a small target calibration set
    (k in {1, 3, 5} randomly drawn calibration families, 500 draws; plus leave-one-family-out
    intercept calibration as the full-target-intercept upper bound).
  - Evaluates MAPE (%), median multiplicative error, and log-RMSE strictly on the
    disjoint held-out target families.
  - Compares against zero-shot transfer and within-target LOKF P2.

Writes figures/intercept_calibration.json.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "measurements", "raw")
sys.path.insert(0, HERE)
from analyze_extended import fit_pow_ps, load  # noqa: E402
from transfer_experiment import SETUP_FILES, config_key  # noqa: E402


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ape = np.abs(y - p) / y
    log_err = np.log(y) - np.log(p)
    return {
        "mape": float(np.mean(ape) * 100.0),
        "medape": float(np.median(ape) * 100.0),
        "medmult": float(np.exp(np.median(np.abs(log_err)))),
        "logrmse": float(np.sqrt(np.mean(log_err ** 2))),
    }


def eval_zero_shot(tr, te):
    c, _ = fit_pow_ps(tr)
    p = np.exp(c[0] + c[1] * np.log(te["flops_per_sample"].to_numpy(float)))
    return metrics(te["j_per_sample_median"].to_numpy(float), p), c


def eval_lokf_target(te):
    ys, ps = [], []
    for f in sorted(te["family"].unique()):
        cal = te[te["family"] != f]
        ho = te[te["family"] == f]
        c, _ = fit_pow_ps(cal)
        p = np.exp(c[0] + c[1] * np.log(ho["flops_per_sample"].to_numpy(float)))
        ys.append(ho["j_per_sample_median"].to_numpy(float))
        ps.append(p)
    return metrics(np.concatenate(ys), np.concatenate(ps))


def eval_intercept_lokf(b1_src, te):
    ys, ps = [], []
    for f in sorted(te["family"].unique()):
        cal = te[te["family"] != f]
        ho = te[te["family"] == f]
        b0 = float(np.mean(
            np.log(cal["j_per_sample_median"].to_numpy(float))
            - b1_src * np.log(cal["flops_per_sample"].to_numpy(float))
        ))
        p = np.exp(b0 + b1_src * np.log(ho["flops_per_sample"].to_numpy(float)))
        ys.append(ho["j_per_sample_median"].to_numpy(float))
        ps.append(p)
    return metrics(np.concatenate(ys), np.concatenate(ps))


def eval_intercept_few_fam(b1_src, te, k, n_draws=500, seed=42):
    rng = np.random.default_rng(seed)
    fams = sorted(te["family"].unique())
    mapes, medmults, logrmses = [], [], []
    for _ in range(n_draws):
        cal_fams = set(rng.choice(fams, size=k, replace=False))
        cal = te[te["family"].isin(cal_fams)]
        ho = te[~te["family"].isin(cal_fams)]
        b0 = float(np.mean(
            np.log(cal["j_per_sample_median"].to_numpy(float))
            - b1_src * np.log(cal["flops_per_sample"].to_numpy(float))
        ))
        p = np.exp(b0 + b1_src * np.log(ho["flops_per_sample"].to_numpy(float)))
        m = metrics(ho["j_per_sample_median"].to_numpy(float), p)
        mapes.append(m["mape"])
        medmults.append(m["medmult"])
        logrmses.append(m["logrmse"])
    return {
        "k_fams": k,
        "mape_median": float(np.median(mapes)),
        "mape_iqr": [float(np.percentile(mapes, 25)), float(np.percentile(mapes, 75))],
        "medmult_median": float(np.median(medmults)),
        "medmult_iqr": [float(np.percentile(medmults, 25)), float(np.percentile(medmults, 75))],
        "logrmse_median": float(np.median(logrmses)),
        "logrmse_iqr": [float(np.percentile(logrmses, 25)), float(np.percentile(logrmses, 75))],
    }


def eval_intercept_few_cfg(b1_src, te, k_cfg, n_draws=500, seed=42):
    """Also test random k_cfg calibration configurations (stratified by distinct families)."""
    rng = np.random.default_rng(seed)
    fams = sorted(te["family"].unique())
    mapes, medmults, logrmses = [], [], []
    for _ in range(n_draws):
        cal_fams = rng.choice(fams, size=k_cfg, replace=False)
        cal_idx = [int(rng.choice(te.index[te["family"] == f])) for f in cal_fams]
        cal = te.loc[cal_idx]
        ho = te[~te["family"].isin(set(cal_fams))]
        b0 = float(np.mean(
            np.log(cal["j_per_sample_median"].to_numpy(float))
            - b1_src * np.log(cal["flops_per_sample"].to_numpy(float))
        ))
        p = np.exp(b0 + b1_src * np.log(ho["flops_per_sample"].to_numpy(float)))
        m = metrics(ho["j_per_sample_median"].to_numpy(float), p)
        mapes.append(m["mape"])
        medmults.append(m["medmult"])
        logrmses.append(m["logrmse"])
    return {
        "k_cfgs": k_cfg,
        "mape_median": float(np.median(mapes)),
        "medmult_median": float(np.median(medmults)),
        "logrmse_median": float(np.median(logrmses)),
    }


def main():
    data = {s: load([os.path.join(RAW, f)]) for s, f in SETUP_FILES.items()}
    common = set.intersection(*[set(config_key(d)) for d in data.values()])
    matched = {s: d[config_key(d).isin(common)].copy().reset_index(drop=True) for s, d in data.items()}

    out = {"matched_configs": len(next(iter(matched.values()))), "within_target_lokf": {}, "slopes": {}, "pairs": []}
    print("=== Within-target P2 LOKF (matched 37 configs, 17 families) ===")
    for s, df in matched.items():
        c, _ = fit_pow_ps(df)
        m = eval_lokf_target(df)
        out["slopes"][s] = {"b0": float(c[0]), "b1": float(c[1])}
        out["within_target_lokf"][s] = m
        print(f"  {s:>10}: b0={c[0]:+.3f}, b1={c[1]:.3f} | LOKF MAPE={m['mape']:6.1f}%, medmult={m['medmult']:.2f}x, logRMSE={m['logrmse']:.2f}")

    print("\n=== Cross-setup P2: Zero-shot vs Intercept-only Calibration (source slope fixed) ===")
    print(f"{'Source -> Target':<26} | {'Zero-shot MAPE / Mult':<22} | {'k=3 fam MAPE / Mult':<20} | {'k=5 fam MAPE / Mult':<20} | {'LOKF-int MAPE / Mult':<20}")
    print("-" * 118)
    for src, tgt in itertools.permutations(matched, 2):
        tr, te = matched[src], matched[tgt]
        zs, c_src = eval_zero_shot(tr, te)
        b1_src = float(c_src[1])
        k1 = eval_intercept_few_fam(b1_src, te, k=1)
        k3 = eval_intercept_few_fam(b1_src, te, k=3)
        k5 = eval_intercept_few_fam(b1_src, te, k=5)
        c3 = eval_intercept_few_cfg(b1_src, te, k_cfg=3)
        c5 = eval_intercept_few_cfg(b1_src, te, k_cfg=5)
        lokf_int = eval_intercept_lokf(b1_src, te)
        row = {
            "source": src,
            "target": tgt,
            "b1_source": b1_src,
            "zero_shot": zs,
            "intercept_k1_fam": k1,
            "intercept_k3_fam": k3,
            "intercept_k5_fam": k5,
            "intercept_k3_cfg": c3,
            "intercept_k5_cfg": c5,
            "intercept_lokf": lokf_int,
        }
        out["pairs"].append(row)
        print(
            f"{src:>10} -> {tgt:<12} | "
            f"{zs['mape']:7.1f}% / {zs['medmult']:5.2f}x     | "
            f"{k3['mape_median']:6.1f}% / {k3['medmult_median']:5.2f}x    | "
            f"{k5['mape_median']:6.1f}% / {k5['medmult_median']:5.2f}x    | "
            f"{lokf_int['mape']:6.1f}% / {lokf_int['medmult']:5.2f}x"
        )

    dst = os.path.join(ROOT, "figures", "intercept_calibration.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", dst)


if __name__ == "__main__":
    main()
