"""Interleaved same-FLOP stride sweep on laptop CPU (contiguous dot vs stride-s dot).

Fixed n effective elements (2^20) and identical FLOPs (2n) for every variant;
only the access pattern changes.  Each round measures contiguous, then the
stride-2/4/8/16 variants in alternating order, yielding one paired ratio to the
contiguous baseline per round.  Round-level pairing controls slow session drift.

Usage:
  python scripts/run_layout_stride_sweep.py --reps 12 --target-sec 4.0 \
      --out measurements/raw/layout_stride_sweep_cpu.csv
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from energy_backends import IPGEnergy


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--target-sec", type=float, default=4.0)
    ap.add_argument("--idle-sec", type=float, default=1.0)
    ap.add_argument("--out", default="measurements/raw/layout_stride_sweep_cpu.csv")
    return ap.parse_args()


def main():
    args = parse_args()
    n = 1 << 20
    strides = (2, 4, 8, 16)
    rng = np.random.default_rng(7)
    h = rng.standard_normal(n)
    bufs = {s: rng.standard_normal(s * n) for s in strides}
    x_contig = rng.standard_normal(n)
    meter = IPGEnergy()

    def measure(buf, view, iters):
        e0 = meter.read_energy_j()
        t0 = time.perf_counter()
        time.sleep(args.idle_sec)
        e1 = meter.read_energy_j()
        idle_rate = (e1 - e0) / (time.perf_counter() - t0)
        e2 = meter.read_energy_j()
        t2 = time.perf_counter()
        for _ in range(iters):
            np.dot(view, h)
        e3 = meter.read_energy_j()
        dt = time.perf_counter() - t2
        net = max(0.0, (e3 - e2) - idle_rate * dt)
        return net / (iters * n), dt

    def calibrate(buf, view):
        for _ in range(1):
            np.dot(view, h)
        t0 = time.perf_counter()
        for _ in range(1):
            np.dot(view, h)
        dt = time.perf_counter() - t0
        return max(1, int(round(args.target_sec / dt)))

    iters = {"contig": calibrate(x_contig, x_contig)}
    for s in strides:
        iters[s] = calibrate(bufs[s], bufs[s][::s])
    print("iters:", iters, flush=True)

    rows = []
    for r in range(1, args.reps + 1):
        # alternate the order of stride variants per round
        order = strides if r % 2 == 1 else tuple(reversed(strides))
        order = ("contig",) + order
        vals = {}
        for name in order:
            if name == "contig":
                e, _ = measure(x_contig, x_contig, iters["contig"])
            else:
                e, _ = measure(bufs[name], bufs[name][::name], iters[name])
            vals[name] = e
        base = vals["contig"]
        for name in order[1:]:
            rows.append({
                "platform": "laptop_cpu",
                "round": r,
                "stride": name,
                "j_per_sample": vals[name],
                "ratio_over_contig": vals[name] / base if base > 0 else float("nan"),
            })
        print(
            "round", r,
            "contig=%.3e" % base,
            " ".join("s%d=%.2f" % (s, vals[s] / base) for s in strides),
            flush=True,
        )

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rng2 = np.random.default_rng(7)
    for s in strides:
        ratios = np.array(
            [x["ratio_over_contig"] for x in rows if x["stride"] == s and np.isfinite(x["ratio_over_contig"])]
        )
        boot = np.median(rng2.choice(ratios, size=(20000, len(ratios)), replace=True), axis=1)
        print(
            f"stride {s}: median ratio={np.median(ratios):.2f}  "
            f"95% CI=[{np.percentile(boot,2.5):.2f}, {np.percentile(boot,97.5):.2f}]  "
            f"line-floor={min(s,8):.0f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
