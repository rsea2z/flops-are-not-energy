"""Main numeric audit: reproduce all four-setup predictor metrics, bootstrap CIs,
matched-configuration comparisons, and censoring diagnostics.

Outputs a JSON file (figures/audit_main.json) plus a human-readable report.
All bootstrap quantities use seed 7 and 2,000 replicates unless stated.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import analyze_extended as AE  # noqa: E402

FAM = AE.FAM
DEDUPE_COLS = ["platform", "kernel", "n", "channels", "taps", "lag", "stride",
               "kern", "batch", "frame", "hop", "deg"]

PLATFORMS = [
    ("laptop_cpu", ["laptop_cpu_ext.csv"]),
    ("a6000_gpu", ["a6000_gpu_ext.csv", "a6000_gpu_ext2.csv"]),
    ("a6000_gpu2", ["a6000_gpu2_ext.csv", "a6000_gpu2_ext2.csv"]),
    ("gpu_4090", ["gpu_4090_ext.csv", "gpu_4090_ext2.csv"]),
]

MERGED_FILES = {
    "laptop_cpu": "laptop_cpu_ext.csv",
    "a6000_gpu": "a6000_gpu_merged.csv",
    "a6000_gpu2": "a6000_gpu2_merged.csv",
    "gpu_4090": "gpu_4090_merged.csv",
}


def raw_path(name):
    return os.path.join(ROOT, "measurements", "raw", name)


def load_raw(platform, files, prefer_pass2=False):
    frames = [pd.read_csv(raw_path(f)) for f in files]
    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in DEDUPE_COLS if c in df.columns]
    if prefer_pass2:
        df = df.iloc[::-1]  # reverse so the LAST file (pass 2) wins on dedupe
    df = df.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
    df = df[df["j_per_sample_median"] > 0].copy()
    df["mem_per_sample"] = df["mem_bytes"] / df["samples_per_iter"]
    df["flops_per_sample"] = df["flops"] / df["samples_per_iter"]
    df["ai"] = df["flops_per_sample"] / df["mem_per_sample"]
    df["family"] = df["kernel"].map(FAM)
    return df


def config_key(row):
    def getv(name):
        if isinstance(row, pd.Series):
            v = row.get(name)
        else:
            v = getattr(row, name, None)
        return v

    parts = [str(getv("kernel"))]
    for c in ["n", "channels", "taps", "lag", "stride", "kern", "batch",
              "frame", "hop", "deg"]:
        v = getv(c)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            parts.append(f"{c}={v}")
    return tuple(parts)


def loo_metrics(g):
    """LOO per-config APE and log error for P1-P4; returns dict with MAPE,
    median/90th APE and log-RMSE."""
    out = {"mape": {}, "logrmse": {}, "med_ape": {}, "p90_ape": {}}
    specs = [
        ("P1", AE.loo_mape, None, True),
        ("P2", AE.loo_mape, ["flops_per_sample"], False),
        ("P3", AE.loo_mape, ["flops_per_sample", "mem_per_sample"], False),
        ("P4", AE.loo_mape, ["mem_per_sample"], False),
    ]
    errs = {}
    for name, fn, cols, linear in specs:
        if name == "P1":
            errs[name] = []
            for i in range(len(g)):
                tr = g.drop(index=g.index[i])
                row = g.iloc[[i]]
                a = float(np.sum(tr["flops_per_sample"] * tr["j_per_sample_median"]) /
                          np.sum(tr["flops_per_sample"] ** 2))
                p = a * row["flops_per_sample"].iloc[0]
                y = float(row["j_per_sample_median"].iloc[0])
                errs[name].append(abs(y - p) / y)
        else:
            errs[name] = []
            for i in range(len(g)):
                tr = g.drop(index=g.index[i])
                row = g.iloc[[i]]
                c, _ = AE.fit_pow_ps(tr) if name == "P2" else (
                    AE.fit_pm_ps(tr) if name == "P3" else AE.fit_mem_ps(tr))
                X = np.hstack([np.ones((1, 1)),
                               np.log(row[cols].to_numpy(float))])
                p = float(np.exp(X @ c)[0])
                y = float(row["j_per_sample_median"].iloc[0])
                errs[name].append(abs(y - p) / y)
    for name in errs:
        a = np.array(errs[name])
        out["mape"][name] = float(np.mean(a) * 100)
        out["med_ape"][name] = float(np.median(a) * 100)
        out["p90_ape"][name] = float(np.percentile(a, 90) * 100)
        # log error per config for log-RMSE
        le = []
        for i in range(len(g)):
            tr = g.drop(index=g.index[i])
            row = g.iloc[[i]]
            y = float(row["j_per_sample_median"].iloc[0])
            if name == "P1":
                a0 = float(np.sum(tr["flops_per_sample"] * tr["j_per_sample_median"]) /
                           np.sum(tr["flops_per_sample"] ** 2))
                p = a0 * row["flops_per_sample"].iloc[0]
            else:
                cols2 = {"P2": ["flops_per_sample"],
                         "P3": ["flops_per_sample", "mem_per_sample"],
                         "P4": ["mem_per_sample"]}[name]
                fitter = {"P2": AE.fit_pow_ps, "P3": AE.fit_pm_ps,
                          "P4": AE.fit_mem_ps}[name]
                c, _ = fitter(tr)
                X = np.hstack([np.ones((1, 1)),
                               np.log(row[cols2].to_numpy(float))])
                p = float(np.exp(X @ c)[0])
            le.append((np.log(y) - np.log(p)) ** 2)
        out["logrmse"][name] = float(np.sqrt(np.mean(le)))
    return out


def exponent_family_bootstrap(g, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    fams = g["family"].unique()
    exps = []
    for _ in range(n_boot):
        picked = rng.choice(fams, len(fams), replace=True)
        sub = pd.concat([g[g["family"] == f] for f in picked], ignore_index=True)
        try:
            c, _ = AE.fit_pow_ps(sub)
            exps.append(float(c[1]))
        except Exception:
            continue
    return float(np.percentile(exps, 2.5)), float(np.percentile(exps, 97.5))


def lokf_per_family_ape(g, fitter, cols):
    """Per-family mean LOKF APE (percent)."""
    fam_ape = {}
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        c, _ = fitter(tr)
        X = np.hstack([np.ones((len(te), 1)),
                       np.log(te[cols].to_numpy(float))])
        p = np.exp(X @ c)
        fam_ape[f] = float(np.mean(
            np.abs(te["j_per_sample_median"].to_numpy() - p) /
            te["j_per_sample_median"].to_numpy()) * 100)
    return fam_ape


def delta23_bootstrap(g, n_boot=2000, seed=7):
    """Family-macro LOKF difference Delta23 = mean_f(APE_P3,f - APE_P2,f),
    with a percentile CI from resampling the fixed per-family differences."""
    d2 = lokf_per_family_ape(g, AE.fit_pow_ps, ["flops_per_sample"])
    d3 = lokf_per_family_ape(g, AE.fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
    fams = sorted(d2.keys())
    diffs = np.array([d3[f] - d2[f] for f in fams])
    point = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        picked = rng.choice(fams, len(fams), replace=True)
        boot.append(float(np.mean([d3[f] - d2[f] for f in picked])))
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def censored_stats(df):
    """Count retained configs with at least one rep <= 0 after idle subtraction."""
    n_cens = 0
    for row in df.itertuples(index=False):
        vals = [float(v) for v in str(row.j_per_sample_all).split(";")]
        if any(v <= 0 for v in vals):
            n_cens += 1
    return n_cens


def main():
    data = {}
    excl_report = {}
    merged_ok = {}
    for platform, files in PLATFORMS:
        merged = pd.read_csv(raw_path(MERGED_FILES[platform]))
        merged_set = set(tuple(config_key(r) for r in
                               merged.itertuples(index=False)))
        raw = pd.concat([pd.read_csv(raw_path(f)) for f in files],
                        ignore_index=True)
        cols = [c for c in DEDUPE_COLS if c in raw.columns]
        raw = raw.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
        n_raw_unique = len(raw)
        excl = raw[raw["j_per_sample_median"] <= 0]
        recons = load_raw(platform, files, prefer_pass2=True)
        recons_set = set(tuple(config_key(r) for r in
                               recons.itertuples(index=False)))
        merged_ok[platform] = (merged_set == recons_set, len(merged_set),
                               len(recons_set))
        data[platform] = recons
        # canonical exclusion lists produced by rebuild_merged.py
        excl_csv = os.path.join(ROOT, "measurements", "raw",
                                f"excluded_{platform}.csv")
        excl_rows = []
        if os.path.exists(excl_csv):
            exdf = pd.read_csv(excl_csv)
            for r in exdf.itertuples(index=False):
                excl_rows.append({
                    "kernel": r.kernel, "n": getattr(r, "n", None),
                    "kern": getattr(r, "kern", None), "taps": getattr(r, "taps", None),
                    "stride": getattr(r, "stride", None),
                    "channels": getattr(r, "channels", None),
                    "frame": getattr(r, "frame", None),
                    "hop": getattr(r, "hop", None),
                    "batch": getattr(r, "batch", None),
                    "deg": getattr(r, "deg", None),
                    "lag": getattr(r, "lag", None),
                })
        n_excl = n_raw_unique - len(recons)
        excl_report[platform] = {
            "n_raw_unique": n_raw_unique, "n_excluded": n_excl,
            "n_retained": len(recons),
            "excluded": excl_rows,
        }
        print(f"[{platform}] unique={n_raw_unique} excluded={n_excl} "
              f"retained={len(recons)} merged_match={merged_ok[platform]}")
        for r in excl_rows:
            print("   EXCL", r)

    # ---- per-platform metrics ----
    summary = {}
    matched_keys = None
    for platform in PLATFORMS:
        p = platform[0]
        g = data[p]
        loo = loo_metrics(g)
        k2 = AE.lokf_mape(g, AE.fit_pow_ps, ["flops_per_sample"])
        k3 = AE.lokf_mape(g, AE.fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        q2 = AE.lokf_logrmse(g, AE.fit_pow_ps, ["flops_per_sample"])
        q3 = AE.lokf_logrmse(g, AE.fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        c2, _ = AE.fit_pow_ps(g)
        c3, _ = AE.fit_pm_ps(g)
        exp_lo, exp_hi = exponent_family_bootstrap(g)
        d23, d23_lo, d23_hi = delta23_bootstrap(g)
        (inter_err, p3_err, inter_med, inter_p90, p3_med, p3_p90,
         fam_inter, fam_p3) = AE.family_nested_cv_interaction(g)
        int_lo, int_hi = AE.family_bootstrap_interaction_diff(fam_inter, fam_p3)
        n_cens = censored_stats(g)
        # near-floor robustness: drop the 5 smallest-median configs
        g_floor = g.sort_values("j_per_sample_median").iloc[5:]
        p2_floor = AE.loo_mape(g_floor, AE.fit_pow_ps, ["flops_per_sample"])
        p3_floor = AE.loo_mape(g_floor, AE.fit_pm_ps,
                               ["flops_per_sample", "mem_per_sample"])
        keys = set(tuple(config_key(r) for r in g.itertuples(index=False)))
        matched_keys = keys if matched_keys is None else (matched_keys & keys)
        summary[p] = {
            "n": len(g), "families": int(g["family"].nunique()),
            "n_censored_reps_gt0_any": int(n_cens),
            "p1_loo_mape": loo["mape"]["P1"], "p2_loo_mape": loo["mape"]["P2"],
            "p3_loo_mape": loo["mape"]["P3"], "p4_loo_mape": loo["mape"]["P4"],
            "p2_lokf_mape": k2, "p3_lokf_mape": k3,
            "p1_loo_logrmse": loo["logrmse"]["P1"],
            "p2_loo_logrmse": loo["logrmse"]["P2"],
            "p3_loo_logrmse": loo["logrmse"]["P3"],
            "p4_loo_logrmse": loo["logrmse"]["P4"],
            "p2_lokf_logrmse": q2, "p3_lokf_logrmse": q3,
            "p2_mult_factor_lokf": float(np.exp(q2)),
            "p3_mult_factor_lokf": float(np.exp(q3)),
            "p2_mult_factor_loo": float(np.exp(loo["logrmse"]["P2"])),
            "p3_mult_factor_loo": float(np.exp(loo["logrmse"]["P3"])),
            "p2_loo_med_ape": loo["med_ape"]["P2"],
            "p3_loo_med_ape": loo["med_ape"]["P3"],
            "p2_loo_p90_ape": loo["p90_ape"]["P2"],
            "p3_loo_p90_ape": loo["p90_ape"]["P3"],
            "p2_exp": float(c2[1]), "p3_b1": float(c3[1]),
            "p3_b2": float(c3[2]),
            "exp_ci": [exp_lo, exp_hi],
            "delta23": d23, "delta23_ci": [d23_lo, d23_hi],
            "inter_mape": inter_err, "p3_lokf_mape_cv": p3_err,
            "inter_boot_ci": [int_lo, int_hi],
            "p2_loo_floor5": p2_floor, "p3_loo_floor5": p3_floor,
            "min_energy": float(g["j_per_sample_median"].min()),
        }
        print(f"\n==== {p}: n={len(g)} families={g['family'].nunique()} ====")
        print(f"  P1 LOO {loo['mape']['P1']:.1f} | P2 LOO {loo['mape']['P2']:.1f} "
              f"LOKF {k2:.1f} | P3 LOO {loo['mape']['P3']:.1f} LOKF {k3:.1f} | "
              f"P4 LOO {loo['mape']['P4']:.1f}")
        print(f"  log-RMSE LOO P1-P4: {loo['logrmse']['P1']:.3f}/"
              f"{loo['logrmse']['P2']:.3f}/{loo['logrmse']['P3']:.3f}/"
              f"{loo['logrmse']['P4']:.3f}; LOKF P2/P3: {q2:.3f}/{q3:.3f}")
        print(f"  mult factor LOKF P2/P3: {np.exp(q2):.2f}x/{np.exp(q3):.2f}x; "
              f"LOO P2/P3: {np.exp(loo['logrmse']['P2']):.2f}x/"
              f"{np.exp(loo['logrmse']['P3']):.2f}x")
        print(f"  LOO median APE P2/P3: {loo['med_ape']['P2']:.1f}/"
              f"{loo['med_ape']['P3']:.1f}; 90th: {loo['p90_ape']['P2']:.1f}/"
              f"{loo['p90_ape']['P3']:.1f}")
        print(f"  P2 exp {c2[1]:.3f} CI [{exp_lo:.2f},{exp_hi:.2f}]; "
              f"P3 b1 {c3[1]:.3f} b2 {c3[2]:.3f}")
        print(f"  Delta23 {d23:.1f} CI [{d23_lo:.1f},{d23_hi:.1f}]")
        print(f"  interaction {inter_err:.1f} vs P3 {p3_err:.1f} CI "
              f"[{int_lo:.1f},{int_hi:.1f}]")
        print(f"  censored(any rep<=0)={n_cens}; floor-5 P2/P3 LOO: "
              f"{p2_floor:.1f}/{p3_floor:.1f}; min energy {g['j_per_sample_median'].min():.2e}")

    # ---- matched-config sensitivity ----
    matched = {p: g[g.apply(lambda r: tuple(config_key(r)) in matched_keys,
                            axis=1)] for p, g in data.items()}
    match_report = {
        "n_matched_configs": len(matched_keys),
        "matched_families": sorted({r.family for g in matched.values()
                                    for r in g.itertuples(index=False)}),
        "platforms": {},
    }
    print(f"\n==== matched-config sensitivity: {len(matched_keys)} configs ====")
    for p, g in matched.items():
        k2 = AE.lokf_mape(g, AE.fit_pow_ps, ["flops_per_sample"])
        k3 = AE.lokf_mape(g, AE.fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
        d23, d23_lo, d23_hi = delta23_bootstrap(g)
        match_report["platforms"][p] = {
            "n": len(g), "families": int(g["family"].nunique()),
            "p2_lokf": k2, "p3_lokf": k3, "delta23": d23,
            "delta23_ci": [d23_lo, d23_hi],
        }
        print(f"  {p}: n={len(g)} fam={g['family'].nunique()} "
              f"P2 LOKF {k2:.1f} P3 LOKF {k3:.1f} Delta23 {d23:.1f} "
              f"[{d23_lo:.1f},{d23_hi:.1f}]")

    out = {"summary": summary, "exclusions": excl_report,
           "merged_matches": merged_ok, "matched": match_report}
    with open(os.path.join(ROOT, "figures", "audit_main.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nwrote figures/audit_main.json")


if __name__ == "__main__":
    main()
