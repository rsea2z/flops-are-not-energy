"""Interleaved same-FLOP layout experiment (dot vs dot_strided) with paired rounds.

Each round measures contiguous dot then strided dot in immediate succession with the
same idle-baseline protocol, yielding one paired ratio per round. Round-level pairing
controls slow session drift (temperature, clocks, background load).

Usage:
  CPU:  python run_layout_interleaved.py --platform laptop_cpu --reps 12 --out measurements/raw/layout_interleaved_cpu.csv
  GPU:  python run_layout_interleaved.py --platform a6000_gpu --device 0 --reps 12 --out measurements/raw/layout_interleaved_a6000.csv
"""
from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from kernels import features, gen_inputs, samples_per_iter


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="laptop_cpu")
    ap.add_argument("--reps", type=int, default=12, help="number of interleaved rounds")
    ap.add_argument("--target-sec", type=float, default=4.0)
    ap.add_argument("--out", default="measurements/raw/layout_interleaved.csv")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--idle-sec", type=float, default=1.0)
    return ap.parse_args()


def main():
    args = parse_args()
    n = 1 << 20
    cfg_dot = {"n": n}
    cfg_str = {"n": n}
    rng = np.random.default_rng(7)
    sp = samples_per_iter("dot", cfg_dot)

    if args.platform == "laptop_cpu":
        from energy_backends import IPGEnergy

        meter = IPGEnergy()
        inputs = {
            "dot": gen_inputs("dot", cfg_dot, rng),
            "dot_strided": gen_inputs("dot_strided", cfg_str, rng),
        }

        def measure(name, iters):
            from kernels import run_cpu

            e0 = meter.read_energy_j()
            t0 = time.perf_counter()
            time.sleep(args.idle_sec)
            e1 = meter.read_energy_j()
            idle_rate = (e1 - e0) / (time.perf_counter() - t0)
            e2 = meter.read_energy_j()
            t2 = time.perf_counter()
            run_cpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], iters)
            e3 = meter.read_energy_j()
            dt = time.perf_counter() - t2
            net = max(0.0, (e3 - e2) - idle_rate * dt)
            return net / (iters * sp), dt

        def calibrate(name):
            from kernels import run_cpu

            run_cpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], 1)
            t0 = time.perf_counter()
            run_cpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], 1)
            return max(1, int(round(args.target_sec / (time.perf_counter() - t0))))
    else:
        import torch
        from run_gpu import PynvmlMeter
        from run_gpu import gpu_inputs, run_gpu

        device = torch.device(f"cuda:{args.device}")
        torch.cuda.set_device(device)
        inputs = {
            "dot": gpu_inputs("dot", cfg_dot, rng, device),
            "dot_strided": gpu_inputs("dot_strided", cfg_str, rng, device),
        }

        def measure(name, iters):
            m = PynvmlMeter(
                interval=0.02,
                count=int((2 * args.idle_sec + args.target_sec + 1.0) / 0.02) + 40,
                device=args.device,
            )
            m.start()
            time.sleep(args.idle_sec)
            t_b = time.time()
            run_gpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], iters)
            t_e = time.time()
            time.sleep(args.idle_sec)
            m.stop()
            idle = [p for t, p in m.rows if t < t_b or t > t_e]
            idle_p = float(np.median(idle)) if idle else 0.0
            busy = [(t, p) for t, p in m.rows if t_b <= t <= t_e]
            e = 0.0
            for i in range(1, len(busy)):
                e += (busy[i][1] + busy[i - 1][1]) / 2.0 * (busy[i][0] - busy[i - 1][0])
            dt = t_e - t_b
            return max(0.0, e - idle_p * dt) / (iters * sp), dt

        def calibrate(name):
            run_gpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], 1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run_gpu(name, cfg_dot if name == "dot" else cfg_str, inputs[name], 1)
            torch.cuda.synchronize()
            return max(1, int(round(args.target_sec / (time.perf_counter() - t0))))

    it_dot = calibrate("dot")
    it_str = calibrate("dot_strided")
    print(f"{args.platform}: iters dot={it_dot} strided={it_str}")

    rows = []
    for r in range(1, args.reps + 1):
        # alternate start order per round to cancel residual ordering bias
        first, second = ("dot", "dot_strided") if r % 2 == 1 else ("dot_strided", "dot")
        e1, _ = measure(first, it_dot if first == "dot" else it_str)
        e2, _ = measure(second, it_str if second == "dot_strided" else it_dot)
        d, s = (e1, e2) if first == "dot" else (e2, e1)
        rows.append({
            "platform": args.platform,
            "round": r,
            "j_per_sample_dot": d,
            "j_per_sample_strided": s,
            "ratio_strided_over_dot": s / d if d > 0 else float("nan"),
        })
        print(f"round {r}: dot={d:.3e} strided={s:.3e} ratio={s/d if d>0 else float('nan'):.2f}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ratios = np.array([x["ratio_strided_over_dot"] for x in rows if np.isfinite(x["ratio_strided_over_dot"])])
    rng2 = np.random.default_rng(7)
    boot = []
    for _ in range(20000):
        boot.append(np.median(rng2.choice(ratios, len(ratios), replace=True)))
    print(f"{args.platform}: median ratio={np.median(ratios):.2f}  "
          f"round-level bootstrap 95% CI=[{np.percentile(boot,2.5):.2f}, {np.percentile(boot,97.5):.2f}]")


if __name__ == "__main__":
    main()
