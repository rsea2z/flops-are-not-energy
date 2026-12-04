"""CPU energy benchmark runner (Windows + Intel Power Gadget)."""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from energy_backends import IPGEnergy
from kernels import build_configs, features, gen_inputs, run_cpu, samples_per_iter


def time_one_iter(name, cfg, inputs):
    t0 = time.perf_counter()
    run_cpu(name, cfg, inputs, 1)
    return time.perf_counter() - t0


def choose_iters(name, cfg, inputs, target_s, max_iters=20000):
    run_cpu(name, cfg, inputs, 1)  # warmup: exclude first-call overhead
    dt = time_one_iter(name, cfg, inputs)
    if dt <= 0:
        return max_iters, dt
    return max(1, min(max_iters, int(round(target_s / dt)))), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="fft,fir,beamform,sparse")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target-sec", type=float, default=3.0)
    ap.add_argument("--out", default="measurements/raw/laptop_cpu.csv")
    ap.add_argument("--platform", default="laptop_cpu")
    ap.add_argument("--idle-sec", type=float, default=1.0)
    args = ap.parse_args()

    energy = IPGEnergy()
    cfgs = build_configs()
    rng = np.random.default_rng(42)
    rows = []

    for name in args.kernels.split(","):
        for cfg in cfgs[name]:
            inputs = gen_inputs(name, cfg, rng)
            iters, _ = choose_iters(name, cfg, inputs, args.target_sec)
            sp = samples_per_iter(name, cfg)
            feats = features(name, cfg, args.platform)
            rep_vals = []
            for _ in range(args.reps):
                # idle rate before
                e0 = energy.read_energy_j()
                t0 = time.perf_counter()
                time.sleep(args.idle_sec)
                e1 = energy.read_energy_j()
                dt_idle = time.perf_counter() - t0
                idle_rate = (e1 - e0) / dt_idle
                # busy
                e2 = energy.read_energy_j()
                t2 = time.perf_counter()
                run_cpu(name, cfg, inputs, iters)
                e3 = energy.read_energy_j()
                dt_busy = time.perf_counter() - t2
                net = (e3 - e2) - idle_rate * dt_busy
                if net < 0:
                    net = 0.0
                rep_vals.append(net / (iters * sp))
            med = float(np.median(rep_vals))
            rows.append({
                "platform": args.platform,
                "kernel": name,
                **{k: v for k, v in cfg.items()},
                "iters": iters,
                "flops": feats["flops"],
                "mem_bytes": feats["mem_bytes"],
                "cache_ratio": feats["cache_ratio"],
                "scale": feats["scale"],
                "samples_per_iter": sp,
                "j_per_sample_median": med,
                "j_per_sample_all": ";".join(f"{v:.6e}" for v in rep_vals),
                "reps": len(rep_vals),
            })
            print(f"{args.platform} {name} {cfg} -> {med:.4e} J/sample (iters={iters})", flush=True)

    fieldnames = sorted({k for r in rows for k in r.keys()})
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
