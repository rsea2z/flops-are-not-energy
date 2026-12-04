"""Imputation-grid censoring sensitivity analysis.

Sweeps the imputation value assigned to the excluded below-floor configurations
across the full operational interval (0, floor]: eight values spanning three
decades (floor/1000 ... floor). Refits P2/P3 LOKF on retained + re-included rows
at each value and reports the grid minimum per setup, showing whether the
FLOP-proxy failure persists over the entire plausible interval.
Appends results to figures/audit_sensitivity.json under "imputation_grid".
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
from analyze_extended import FAM, fit_pm_ps, fit_pow_ps, load, lokf_mape  # noqa: E402
from audit_sensitivity import EXCLUDED_FILES, KEY, PASS1, PASS2, SETUP_FILES  # noqa: E402


def excluded_features(setup):
    exc = pd.read_csv(os.path.join(RAW, EXCLUDED_FILES[setup]))
    p1 = pd.read_csv(os.path.join(RAW, PASS1[setup]))
    p2path = os.path.join(RAW, PASS2[setup])
    p2 = pd.read_csv(p2path) if os.path.exists(p2path) else None

    def feats(src):
        cols = [c for c in KEY if c in src.columns]
        return src[cols + ["flops", "mem_bytes", "samples_per_iter"]]

    k1 = [c for c in KEY if c in exc.columns]
    joined = exc.merge(feats(p1), on=k1, how="left")
    if p2 is not None:
        k2 = [c for c in KEY if c in p2.columns]
        joined = joined.merge(feats(p2), on=k2, how="left",
                              suffixes=("", "_p2"))
        for c in ("flops", "mem_bytes", "samples_per_iter"):
            joined[c] = joined[c + "_p2"].where(joined[c + "_p2"].notna(),
                                                joined[c])
    f = (joined["flops"] / joined["samples_per_iter"]).to_numpy(float)
    m = (joined["mem_bytes"] / joined["samples_per_iter"]).to_numpy(float)
    fam = joined["kernel"].map(FAM)
    keep = fam.notna().to_numpy()
    return f[keep], m[keep], fam[keep].to_numpy()


def main():
    grid = [1.0 / v for v in (1000, 300, 100, 30, 10, 3, 2)] + [1.0]
    out = {}
    for setup in ("a6000_gpu", "a6000_gpu2", "gpu_4090"):
        retained = load([os.path.join(RAW, SETUP_FILES[setup])])
        floor_s = float(retained["j_per_sample_median"].min())
        f, m, fam = excluded_features(setup)
        rows = []
        for frac in grid:
            aug = pd.DataFrame({
                "j_per_sample_median": floor_s * frac,
                "flops_per_sample": f, "mem_per_sample": m, "family": fam})
            full = pd.concat([retained, aug], ignore_index=True)
            rows.append({
                "frac_of_floor": frac,
                "P2_lokf_mape": lokf_mape(full, fit_pow_ps,
                                          ["flops_per_sample"]),
                "P3_lokf_mape": lokf_mape(full, fit_pm_ps,
                                          ["flops_per_sample",
                                           "mem_per_sample"])})
        out[setup] = {"floor": floor_s, "grid": rows,
                      "min_P2": min(r["P2_lokf_mape"] for r in rows),
                      "min_P3": min(r["P3_lokf_mape"] for r in rows)}
        print(setup, "min over grid: P2 %.1f%%  P3 %.1f%%"
              % (out[setup]["min_P2"], out[setup]["min_P3"]))

    dst = os.path.join(ROOT, "figures", "audit_sensitivity.json")
    with open(dst, encoding="utf-8") as fh:
        data = json.load(fh)
    data["imputation_grid"] = out
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
