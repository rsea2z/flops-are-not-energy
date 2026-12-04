"""Sensitivity and robustness audit across the four-setup DSP benchmark.

Computes four diagnostic analyses from the released raw traces using the same
loaders as analyze_extended.py:

  A. Censoring diagnostics: which families/feature ranges the excluded
     configurations occupy per setup.
  B. Interval-treatment sensitivity: refit P2/P3 LOKF with the excluded
     configurations re-included at bracketing substitute values (half-floor and
     floor = min positive retained median), bracketing the censored truth.
  C. Robust error summaries: LOKF median APE, median absolute log error, and
     per-family APE quartiles (MAPE is mean-level and small-energy sensitive).
  D. Session-aware layout inference: per-session medians for the CPU pair,
     the stride sweep, and every available GPU layout session.

Writes figures/audit_sensitivity.json and prints a readable summary.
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
from analyze_extended import FAM, fit_pm_ps, fit_pow_ps, load, lokf_logrmse, lokf_mape  # noqa: E402

SETUP_FILES = {
    "laptop_cpu": "laptop_cpu_ext.csv",
    "a6000_gpu": "a6000_gpu_merged.csv",
    "a6000_gpu2": "a6000_gpu2_merged.csv",
    "gpu_4090": "gpu_4090_merged.csv",
}
EXCLUDED_FILES = {
    "a6000_gpu": "excluded_a6000_gpu.csv",
    "a6000_gpu2": "excluded_a6000_gpu2.csv",
    "gpu_4090": "excluded_gpu_4090.csv",
}
PASS1 = {
    "a6000_gpu": "a6000_gpu_ext.csv",
    "a6000_gpu2": "a6000_gpu2_ext.csv",
    "gpu_4090": "gpu_4090_ext.csv",
}
PASS2 = {
    "a6000_gpu": "a6000_gpu_ext2.csv",
    "a6000_gpu2": "a6000_gpu2_ext2.csv",
    "gpu_4090": "gpu_4090_ext2.csv",
}
KEY = ["kernel", "n", "channels", "taps", "lag", "stride", "kern", "batch", "frame", "hop", "deg"]


def lokf_family_apes(g, fitter, cols):
    """Per-family mean APE and per-config absolute log errors under LOKF."""
    fam_apes, log_errs = {}, []
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        c, _ = fitter(tr)
        X = np.hstack([np.ones((len(te), 1)), np.log(te[cols].to_numpy(float))])
        p = np.exp(X @ c)
        y = te["j_per_sample_median"].to_numpy()
        fam_apes[f] = float(np.mean(np.abs(y - p) / y) * 100)
        log_errs.extend(np.abs(np.log(y) - np.log(p)).tolist())
    return fam_apes, np.array(log_errs)


def part_c(row, g, label):
    for model, fitter, cols in (("P2", fit_pow_ps, ["flops_per_sample"]),
                                ("P3", fit_pm_ps, ["flops_per_sample", "mem_per_sample"])):
        fam_apes, log_errs = lokf_family_apes(g, fitter, cols)
        a = np.array(list(fam_apes.values()))
        row[f"{label}_{model}_lokf_medape"] = float(np.median(
            np.abs(g["j_per_sample_median"].to_numpy() - _lokf_pred(g, fitter, cols))
            / g["j_per_sample_median"].to_numpy()) * 100)
        row[f"{label}_{model}_lokf_male"] = float(np.median(log_errs))
        row[f"{label}_{model}_lokf_multmed"] = float(np.exp(np.median(log_errs)))
        row[f"{label}_{model}_fam_iqr"] = [float(np.percentile(a, 25)),
                                           float(np.median(a)), float(np.percentile(a, 75))]


def _lokf_pred(g, fitter, cols):
    preds = np.zeros(len(g))
    for f in g["family"].unique():
        tr = g[g["family"] != f]
        te = g[g["family"] == f]
        c, _ = fitter(tr)
        X = np.hstack([np.ones((len(te), 1)), np.log(te[cols].to_numpy(float))])
        preds[(g["family"] == f).to_numpy()] = np.exp(X @ c)
    return preds


def main():
    out = {}

    # ---------------- A + B + C: per-setup retained vs excluded -------------
    for setup, fname in SETUP_FILES.items():
        retained = load([os.path.join(RAW, fname)])
        row = {"retained": len(retained)}

        # C: robust error summaries on the released data
        part_c(row, retained, "main")

        if setup in EXCLUDED_FILES:
            exc = pd.read_csv(os.path.join(RAW, EXCLUDED_FILES[setup]))
            p1 = pd.read_csv(os.path.join(RAW, PASS1[setup]))
            p2path = os.path.join(RAW, PASS2[setup])
            p2 = pd.read_csv(p2path) if os.path.exists(p2path) else None

            def feats(src):
                cols = [c for c in KEY if c in src.columns]
                return src[cols + ["flops", "mem_bytes", "samples_per_iter",
                                   "j_per_sample_median", "j_per_sample_all"]]

            p1f, p2f = feats(p1), (feats(p2) if p2 is not None else None)
            k1 = [c for c in KEY if c in p1f.columns]
            joined = exc.merge(p1f, on=k1, how="left", suffixes=("", "_p1"))
            if p2f is not None:
                k2 = [c for c in KEY if c in p2f.columns]
                joined = joined.merge(p2f, on=k2, how="left", suffixes=("", "_p2"))
            # preferred trace: pass-2 row when present, else pass-1 (frozen rule)
            if p2f is not None:
                joined["pref_med"] = joined["j_per_sample_median_p2"].where(
                    joined["j_per_sample_median_p2"].notna(), joined["j_per_sample_median"])
                joined["pref_all"] = joined["j_per_sample_all_p2"].where(
                    joined["j_per_sample_all_p2"].notna(), joined["j_per_sample_all"])
                joined["pref_spi"] = joined["samples_per_iter_p2"].where(
                    joined["samples_per_iter_p2"].notna(), joined["samples_per_iter"])
                joined["pref_flops"] = joined["flops_p2"].where(
                    joined["flops_p2"].notna(), joined["flops"])
                joined["pref_mem"] = joined["mem_bytes_p2"].where(
                    joined["mem_bytes_p2"].notna(), joined["mem_bytes"])
            else:
                for c in ("j_per_sample_median", "j_per_sample_all", "samples_per_iter",
                          "flops", "mem_bytes"):
                    joined = joined.rename(columns={c: "pref_" + c.split("_", 1)[-1] if False else c})
                joined = joined.rename(columns={
                    "j_per_sample_median": "pref_med", "j_per_sample_all": "pref_all",
                    "samples_per_iter": "pref_spi", "flops": "pref_flops",
                    "mem_bytes": "pref_mem"})

            row["excluded"] = len(joined)
            fam_counts = joined["kernel"].map(FAM).value_counts().to_dict()
            row["excluded_families"] = fam_counts
            row["excluded_flops_per_sample"] = [
                float((joined["pref_flops"] / joined["pref_spi"]).min()),
                float((joined["pref_flops"] / joined["pref_spi"]).max())]
            row["retained_flops_per_sample"] = [
                float(retained["flops_per_sample"].min()), float(retained["flops_per_sample"].max())]
            row["excluded_all_reps_nonpos"] = int(
                sum(all(v <= 0 for v in map(float, str(s).split(";")))
                    for s in joined["pref_all"]))

            # B: interval-treatment sensitivity (bracketing substitutions)
            floor_s = float(retained["j_per_sample_median"].min())
            row["floor_substitute"] = floor_s
            base_p2, base_p3 = lokf_mape(retained, fit_pow_ps, ["flops_per_sample"]), \
                lokf_mape(retained, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])
            row["main_lokf"] = {"P2": base_p2, "P3": base_p3}
            for tag, sub in (("subhalffloor", floor_s / 2.0), ("subfloor", floor_s)):
                aug = pd.concat([retained, pd.DataFrame({
                    "j_per_sample_median": [sub] * len(joined),
                    "flops_per_sample": (joined["pref_flops"] / joined["pref_spi"]).to_numpy(float),
                    "mem_per_sample": (joined["pref_mem"] / joined["pref_spi"]).to_numpy(float),
                    "family": joined["kernel"].map(FAM),
                })], ignore_index=True)
                aug = aug[aug["family"].notna()]
                row[f"{tag}_lokf"] = {
                    "P2": lokf_mape(aug, fit_pow_ps, ["flops_per_sample"]),
                    "P3": lokf_mape(aug, fit_pm_ps, ["flops_per_sample", "mem_per_sample"])}
        else:
            row["excluded"] = 0
        out[setup] = row

    # ---------------- D: session-aware layout inference ---------------------
    rng = np.random.default_rng(7)

    def med_ci(ratios):
        ratios = np.asarray(ratios, float)
        ratios = ratios[np.isfinite(ratios)]
        boot = np.median(rng.choice(ratios, size=(20000, len(ratios)), replace=True), axis=1)
        return {"median": float(np.median(ratios)),
                "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "n": int(len(ratios)), "all_gt1": bool(np.all(ratios > 1))}

    lay = {}
    s1 = pd.read_csv(os.path.join(RAW, "layout_interleaved_cpu.csv"))
    s2 = pd.read_csv(os.path.join(RAW, "layout_interleaved_cpu_session2.csv"))
    lay["cpu_sessions"] = {
        "session1": med_ci(s1["ratio_strided_over_dot"]),
        "session2": med_ci(s2["ratio_strided_over_dot"])}
    sw = pd.read_csv(os.path.join(RAW, "layout_stride_sweep_cpu.csv"))
    sweep = {}
    for s, g in sw.groupby("stride"):
        sweep[str(int(s))] = med_ci(g["ratio_over_contig"])
    lay["cpu_stride_sweep"] = sweep
    for name, f in (("gpu_4090_session1", "layout_interleaved_multi_4090.csv"),
                    ("gpu_4090_session2", "layout_interleaved_multi_4090_session2.csv"),
                    ("a6000_session1", "layout_interleaved_multi_a6000.csv")):
        path = os.path.join(RAW, f)
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        lay[name] = {str(k): med_ci(g["ratio_strided_over_contig"])
                     for k, g in d.groupby("kernel")}
    tri = {}
    for name, f in (("gpu_4090_triton_s1", "triton_stride_4090.csv"),
                    ("gpu_4090_triton_s2", "triton_stride_4090_session2.csv"),
                    ("a6000_triton", "triton_stride_a6000.csv")):
        path = os.path.join(RAW, f)
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path)
        tri[name] = {str(int(k)): med_ci(g["ratio_strided_over_contig"])
                     for k, g in d.groupby("stride")}
    if tri:
        lay["triton_fixed_kernel"] = tri
    out["layout"] = lay

    dst = os.path.join(ROOT, "figures", "audit_sensitivity.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", dst)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
