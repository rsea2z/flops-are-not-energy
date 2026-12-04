"""Canonical merge + exclusion for the four-setup benchmark.

Rule (fixed before fitting):
  1. Concatenate pass-1 and pass-2 files per setup; a pass-2 row replaces the
     pass-1 row for the same configuration (same kernel + parameter values).
  2. A configuration is EXCLUDED if (a) its preferred median idle-subtracted
     energy per sample is <= 0, or (b) at least half of its repetitions fall
     at or below zero after idle subtraction (majority-censored).

Verifies that the rule reproduces the previously released merged CSV files
exactly (same configuration set), then rewrites them deterministically.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.path.join(ROOT, "measurements", "raw")

DEDUPE_COLS = ["kernel", "n", "channels", "taps", "lag", "stride", "kern",
               "batch", "frame", "hop", "deg"]

SETUPS = {
    "laptop_cpu": ["laptop_cpu_ext.csv"],
    "a6000_gpu": ["a6000_gpu_ext.csv", "a6000_gpu_ext2.csv"],
    "a6000_gpu2": ["a6000_gpu2_ext.csv", "a6000_gpu2_ext2.csv"],
    "gpu_4090": ["gpu_4090_ext.csv", "gpu_4090_ext2.csv"],
}

MERGED_NAME = {
    "laptop_cpu": "laptop_cpu_ext.csv",
    "a6000_gpu": "a6000_gpu_merged.csv",
    "a6000_gpu2": "a6000_gpu2_merged.csv",
    "gpu_4090": "gpu_4090_merged.csv",
}


def censor_fraction(row):
    vals = [float(v) for v in str(row["j_per_sample_all"]).split(";")]
    return float(np.mean([v <= 0 for v in vals]))


def config_key(row):
    if isinstance(row, pd.Series):
        getv = lambda c: row.get(c)
    else:
        getv = lambda c: getattr(row, c, None)
    parts = [str(getv("kernel"))]
    for c in ["n", "channels", "taps", "lag", "stride", "kern", "batch",
              "frame", "hop", "deg"]:
        v = getv(c)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            parts.append(f"{c}={v}")
    return tuple(parts)


def main():
    report = {}
    for plat, files in SETUPS.items():
        frames = [pd.read_csv(os.path.join(RAW, f)) for f in files]
        df = pd.concat(frames, ignore_index=True)
        # pass-2 rows win: reverse, dedupe, reverse back to stable order
        df = df.iloc[::-1].drop_duplicates(
            subset=[c for c in DEDUPE_COLS if c in df.columns],
            keep="first").iloc[::-1].reset_index(drop=True)
        n_unique = len(df)
        df["_cens"] = df.apply(censor_fraction, axis=1)
        excl_mask = (df["j_per_sample_median"] <= 0) | (df["_cens"] >= 0.5)
        excl = df[excl_mask].copy()
        kept = df[~excl_mask].drop(columns=["_cens"]).copy()
        kept = kept.sort_values(["kernel", "n"]).reset_index(drop=True)

        old = pd.read_csv(os.path.join(RAW, MERGED_NAME[plat]))
        old_keys = set(tuple(config_key(r) for r in old.itertuples(index=False)))
        new_keys = set(tuple(config_key(r) for r in kept.itertuples(index=False)))
        same = old_keys == new_keys
        report[plat] = {"unique": n_unique, "excluded": len(excl),
                        "retained": len(kept), "matches_released": same}
        print(f"[{plat}] unique={n_unique} excluded={len(excl)} "
              f"retained={len(kept)} matches_released={same}")
        if not same:
            print("   only-in-old:", sorted(old_keys - new_keys))
            print("   only-in-new:", sorted(new_keys - old_keys))
        excl_out = excl[["kernel", "n", "channels", "taps", "lag", "stride",
                         "kern", "batch", "frame", "hop", "deg",
                         "j_per_sample_median", "_cens", "platform"]].copy()
        excl_out.to_csv(os.path.join(RAW, f"excluded_{plat}.csv"), index=False)
        kept.to_csv(os.path.join(RAW, MERGED_NAME[plat]), index=False)
        print("   rewrote merged with deterministic order")
    with open(os.path.join(RAW, "exclusion_report.json"), "w") as f:
        import json
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
