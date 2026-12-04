"""Cross-setup zero-shot transfer experiment across the four benchmark setups.

For each train setup S (full retained data), fit P1/P2/P3, then predict the
matched 37-configuration subset (17 families) of every other setup T.
Reports config-micro MAPE, median multiplicative error, and log-RMSE per
(train, test) pair. Within-setup LOKF numbers from the main results are the
reference rows. Writes figures/transfer_results.json.
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "measurements", "raw")
sys.path.insert(0, HERE)
from analyze_extended import FAM, fit_lin_ps, fit_pm_ps, fit_pow_ps, load  # noqa: E402

SETUP_FILES = {
    "laptop_cpu": "laptop_cpu_ext.csv",
    "a6000_gpu": "a6000_gpu_merged.csv",
    "a6000_gpu2": "a6000_gpu2_merged.csv",
    "gpu_4090": "gpu_4090_merged.csv",
}
KEY = ["kernel", "n", "channels", "taps", "lag", "stride", "kern", "batch", "frame", "hop", "deg"]


def config_key(df):
    return df[KEY].astype(object).where(df[KEY].notna(), None).apply(
        lambda r: tuple(r), axis=1)


def predict(fitter, train, test, cols):
    c, _ = fitter(train)
    if fitter is fit_lin_ps:
        a = c if np.isscalar(c) else c[0]
        return a * test["flops_per_sample"].to_numpy(float)
    X = np.hstack([np.ones((len(test), 1)), np.log(test[cols].to_numpy(float))])
    return np.exp(X @ c)


def main():
    data = {s: load([os.path.join(RAW, f)]) for s, f in SETUP_FILES.items()}

    # matched configs: intersection of config keys across setups
    keys = [set(config_key(d)) for d in data.values()]
    common = set.intersection(*keys)
    matched = {s: d[config_key(d).isin(common)].copy() for s, d in data.items()}
    fams = sorted(set().union(*[set(matched[s]["family"]) for s in matched]))

    out = {"matched_configs": int(min(len(v) for v in matched.values())),
           "matched_families": int(len(fams)), "cells": []}
    print(f"matched configs per setup: {[len(matched[s]) for s in matched]}",
          f"families: {len(fams)}")

    for train, test in itertools.permutations(matched, 2):
        tr, te = matched[train], matched[test]
        cell = {"train": train, "test": test}
        for model, fitter, cols in (("P1", fit_lin_ps, None),
                                    ("P2", fit_pow_ps, ["flops_per_sample"]),
                                    ("P3", fit_pm_ps,
                                     ["flops_per_sample", "mem_per_sample"])):
            p = predict(fitter, tr, te, cols)
            y = te["j_per_sample_median"].to_numpy()
            ape = np.abs(y - p) / y
            cell[model] = {
                "mape": float(np.mean(ape) * 100),
                "medape": float(np.median(ape) * 100),
                "medmult": float(np.exp(np.median(np.abs(
                    np.log(y) - np.log(p))))),
                "logrmse": float(np.sqrt(np.mean(
                    (np.log(y) - np.log(p)) ** 2))),
            }
        out["cells"].append(cell)
        print(f"{train:>10} -> {test:<10} P2 MAPE {cell['P2']['mape']:8.1f}% "
              f"medmult {cell['P2']['medmult']:.2f}x | P3 MAPE "
              f"{cell['P3']['mape']:8.1f}%")

    dst = os.path.join(ROOT, "figures", "transfer_results.json")
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
