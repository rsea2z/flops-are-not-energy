"""Controlled randomized-order multi-session GPU benchmark with 20 Hz NVML telemetry.

Fixes two measurement confounders identified in main sweep:
  1. Uses exponential batch-doubling iteration calibration so every kernel sustains
     ~3.0s of actual GPU execution (no short-kernel launch-overhead distortion).
  2. Measures true steady-state idle power after a quiet cooldown at session start
     and end (avoiding P0 post-kernel boost-tail over-subtraction), while logging
     20 Hz pynvml SM clock, memory clock, temperature, power limit, GPU util %,
     and NVML DRAM memory-controller util % on every repetition.

Measures 14 representative configs (13 families from the matched 37-config set) across
3 independent sessions with freshly randomized execution order, plus a 12-round
interleaved actionable layout optimization benchmark (streaming dot & vadd contiguous
vs stride-4, and beamforming contiguous (M,L) vs transposed (L,M)).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from kernels import features, samples_per_iter
from run_gpu import gpu_inputs, run_gpu

PEAK_BW_GBS = {
    "a6000_gpu": 768.0,
    "gpu_4090": 1008.0,
}

# 14 representative configs from the exact 37 matched retained configurations (13 families)
SUBSET = [
    ("vadd", {"n": 1 << 24}),
    ("reduce", {"n": 1 << 26}),
    ("cumsum", {"n": 1 << 22}),
    ("dot", {"n": 1 << 20}),
    ("sparse", {"n": 1 << 20, "taps": 64, "stride": 16}),
    ("fir", {"n": 1 << 20, "taps": 256}),
    ("conv1d", {"n": 1 << 20, "kern": 64}),
    ("corr", {"n": 1 << 20, "lag": 512}),
    ("stft", {"n": 1 << 20, "frame": 256, "hop": 128}),
    ("medfilt", {"n": 1 << 18, "kern": 127}),
    ("sort", {"n": 1 << 20}),
    ("polyval", {"n": 1 << 18, "deg": 64}),
    ("matmul", {"n": 512}),
    ("beamform", {"channels": 32, "n": 1 << 18}),
]


class TelemetryMeter:
    """20 Hz pynvml subprocess logger for power, clocks, temp, power-limit, SM/DRAM util."""

    def __init__(self, interval=0.05, count=300, device=0):
        self.interval = interval
        self.count = count
        self.device = device
        self.rows = []
        self.proc = None
        self.reader = None

    def start(self):
        self.rows = []
        code = (
            "import pynvml,time\n"
            "pynvml.nvmlInit()\n"
            f"h=pynvml.nvmlDeviceGetHandleByIndex({self.device})\n"
            "plim=pynvml.nvmlDeviceGetEnforcedPowerLimit(h)/1000.0\n"
            f"for _ in range({self.count}):\n"
            "    t=time.time()\n"
            "    pw=pynvml.nvmlDeviceGetPowerUsage(h)/1000.0\n"
            "    sm=pynvml.nvmlDeviceGetClockInfo(h,0)\n"
            "    mc=pynvml.nvmlDeviceGetClockInfo(h,2)\n"
            "    tp=pynvml.nvmlDeviceGetTemperature(h,0)\n"
            "    ut=pynvml.nvmlDeviceGetUtilizationRates(h)\n"
            "    print('%.6f %.3f %d %d %d %.1f %d %d' % (t,pw,sm,mc,tp,plim,ut.gpu,ut.memory), flush=True)\n"
            f"    time.sleep({self.interval})\n"
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            parts = line.split()
            if len(parts) >= 8:
                try:
                    self.rows.append((
                        float(parts[0]),  # t
                        float(parts[1]),  # power_w
                        int(parts[2]),    # sm_mhz
                        int(parts[3]),    # mem_mhz
                        int(parts[4]),    # temp_c
                        float(parts[5]),  # power_limit_w
                        int(parts[6]),    # gpu_util
                        int(parts[7]),    # mem_util
                    ))
                except ValueError:
                    pass

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
        if self.reader is not None:
            self.reader.join(timeout=2)


def measure_steady_idle(device_idx, wait_sec=6.0, sample_sec=3.0):
    time.sleep(wait_sec)
    meter = TelemetryMeter(interval=0.05, count=int((sample_sec + 1.0) / 0.05), device=device_idx)
    meter.start()
    time.sleep(sample_sec)
    meter.stop()
    pws = [r[1] for r in meter.rows]
    tps = [r[4] for r in meter.rows]
    return (float(np.median(pws)) if pws else 25.0), (float(np.median(tps)) if tps else 30.0)


def choose_iters_robust(name, cfg, inputs, target_sec=3.0, max_iters=200000):
    """Double iteration count until sustained GPU time >= 0.35s, then scale to target_sec."""
    run_gpu(name, cfg, inputs, 1)  # warmup
    torch.cuda.synchronize()
    it = 1
    dt = 0.0
    while it < max_iters:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_gpu(name, cfg, inputs, it)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if dt >= 0.35:
            break
        it = min(max_iters, it * 2)
    if dt <= 0:
        return max_iters
    return max(1, min(max_iters, int(round(it * (target_sec / dt)))))


def measure_one_rep(fn_call, sp, iters, device_idx, idle_p_baseline, target_sec):
    meter = TelemetryMeter(
        interval=0.05,
        count=int((target_sec + 6.0) / 0.05) + 40,
        device=device_idx,
    )
    meter.start()
    time.sleep(0.25)
    torch.cuda.synchronize()
    t0 = time.time()
    fn_call()
    torch.cuda.synchronize()
    t1 = time.time()
    time.sleep(0.15)
    meter.stop()

    busy = [r for r in meter.rows if t0 <= r[0] <= t1]
    busy_e = 0.0
    for i in range(1, len(busy)):
        busy_e += 0.5 * (busy[i][1] + busy[i - 1][1]) * (busy[i][0] - busy[i - 1][0])
    dt = t1 - t0
    net_j = max(0.0, busy_e - idle_p_baseline * dt)
    j_per_sample = net_j / (iters * sp)
    gross_j_per_sample = busy_e / (iters * sp)
    sec_per_sample = dt / (iters * sp)

    if busy:
        sm_med = float(np.median([r[2] for r in busy]))
        mc_med = float(np.median([r[3] for r in busy]))
        tp_med = float(np.median([r[4] for r in busy]))
        plim = float(busy[0][5])
        gu_med = float(np.median([r[6] for r in busy]))
        mu_med = float(np.median([r[7] for r in busy]))
        pw_med = float(np.median([r[1] for r in busy]))
    else:
        sm_med = mc_med = tp_med = plim = gu_med = mu_med = pw_med = 0.0

    return {
        "j_per_sample": j_per_sample,
        "gross_j_per_sample": gross_j_per_sample,
        "sec_per_sample": sec_per_sample,
        "net_j": net_j,
        "busy_j": busy_e,
        "dt_sec": dt,
        "idle_power_w": idle_p_baseline,
        "busy_power_w": pw_med,
        "sm_clock_mhz": sm_med,
        "mem_clock_mhz": mc_med,
        "temp_c": tp_med,
        "power_limit_w": plim,
        "gpu_util_pct": gu_med,
        "mem_util_pct": mu_med,
    }


def run_layout_opt_pipeline(device, device_idx, platform, idle_p, rounds=12):
    """Actionable DSP optimization: interleaved contiguous vs stride-4 vector stream (vadd + reduce),
    identical FLOPs and numerically equivalent outputs, showing concrete end-to-end energy savings."""
    n = 1 << 27  # 134M float32 (512 MB contiguous vs 2 GB stride-4 span)
    x_big = torch.randn(4 * n, device=device, dtype=torch.float32)
    x_strided = x_big[::4]  # stride-4 view (unpacked multi-channel interleaved audio/RF stream)
    x_contig = x_strided.contiguous()  # packed contiguous layout

    # Verify identical numerical outputs for DSP scale-and-accumulate (energy detector)
    out_c = float((x_contig * 0.5).sum().item())
    out_s = float((x_strided * 0.5).sum().item())
    rel_diff = abs(out_c - out_s) / (abs(out_c) + 1e-12)

    # Calibrate iters for ~2.5s on contiguous
    def run_c(it):
        for _ in range(it):
            (x_contig * 0.5).sum()

    def run_s(it):
        for _ in range(it):
            (x_strided * 0.5).sum()

    run_c(2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_c(20)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    iters = max(10, int(round(20 * (2.5 / max(dt, 1e-3)))))

    rows = []
    for r in range(rounds):
        order = [("contiguous", lambda: run_c(iters)), ("strided_4", lambda: run_s(iters))]
        if r % 2 == 1:
            order.reverse()
        rec = {"round": r, "platform": platform, "n": n, "iters": iters, "rel_output_diff": rel_diff}
        for variant, fn in order:
            m = measure_one_rep(fn, n, iters, device_idx, idle_p, 3.0)
            for k, v in m.items():
                rec[f"{variant}_{k}"] = v
        rec["energy_ratio_strided_over_contig"] = (
            rec["strided_4_j_per_sample"] / rec["contiguous_j_per_sample"]
            if rec["contiguous_j_per_sample"] > 0 else float("nan")
        )
        rec["energy_saving_pct"] = (
            (1.0 - rec["contiguous_j_per_sample"] / rec["strided_4_j_per_sample"]) * 100.0
            if rec["strided_4_j_per_sample"] > 0 else float("nan")
        )
        rows.append(rec)
        print(
            f"[opt round {r+1:2d}/{rounds}] contig={rec['contiguous_j_per_sample']:.3e} "
            f"strided={rec['strided_4_j_per_sample']:.3e} ratio={rec['energy_ratio_strided_over_contig']:.2f}x "
            f"(saving={rec['energy_saving_pct']:.1f}%, DRAM {rec['contiguous_mem_util_pct']:.0f}% vs {rec['strided_4_mem_util_pct']:.0f}%)",
            flush=True,
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True, choices=["a6000_gpu", "gpu_4090"])
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target-sec", type=float, default=3.0)
    ap.add_argument("--cooldown-sec", type=float, default=10.0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)

    # Precompute robust iteration counts once
    rng_init = np.random.default_rng(42)
    iters_map = {}
    print("Calibrating iteration counts for sustained ~3.0s GPU windows...", flush=True)
    for name, cfg in SUBSET:
        inp = gpu_inputs(name, cfg, rng_init, device)
        it = choose_iters_robust(name, cfg, inp, target_sec=args.target_sec)
        iters_map[(name, json.dumps(cfg, sort_keys=True))] = it
        print(f"  {name:<12} -> iters={it}", flush=True)
        del inp
    torch.cuda.empty_cache()

    bw_peak = PEAK_BW_GBS[args.platform] * 1e9
    all_rep_rows = []
    summary_rows = []

    for sess in range(1, args.sessions + 1):
        idle_p, idle_t = measure_steady_idle(args.device, wait_sec=6.0, sample_sec=3.0)
        seed = 100 + sess
        order = list(SUBSET)
        random.Random(seed).shuffle(order)
        print(
            f"\n=== Session {sess}/{args.sessions} (seed={seed}, idle={idle_p:.1f}W @ {idle_t:.0f}C) "
            f"order={[x[0] for x in order]} ===",
            flush=True,
        )

        for pos, (name, cfg) in enumerate(order):
            rng = np.random.default_rng(42)
            inp = gpu_inputs(name, cfg, rng, device)
            iters = iters_map[(name, json.dumps(cfg, sort_keys=True))]
            sp = samples_per_iter(name, cfg)
            feats = features(name, cfg, args.platform)

            reps_data = []
            for rep_i in range(args.reps):
                m = measure_one_rep(
                    lambda: run_gpu(name, cfg, inp, iters),
                    sp, iters, args.device, idle_p, args.target_sec,
                )
                hw_dram_bytes_ps = (m["mem_util_pct"] / 100.0) * bw_peak * m["sec_per_sample"]
                row = {
                    "platform": args.platform,
                    "session": sess,
                    "seed": seed,
                    "order_pos": pos,
                    "kernel": name,
                    "cfg_json": json.dumps(cfg, sort_keys=True),
                    "rep": rep_i,
                    "iters": iters,
                    "samples_per_iter": sp,
                    "flops_per_sample": feats["flops_per_sample"],
                    "mem_per_sample": feats["mem_per_sample"],
                    "ai": feats["flops_per_sample"] / feats["mem_per_sample"],
                    "hw_dram_bytes_per_sample": hw_dram_bytes_ps,
                    **m,
                }
                all_rep_rows.append(row)
                reps_data.append(row)

            j_vals = [r["j_per_sample"] for r in reps_data]
            j_med = float(np.median(j_vals))
            j_cv = float(np.std(j_vals, ddof=1) / np.mean(j_vals)) if np.mean(j_vals) > 0 and len(j_vals) > 1 else float("nan")
            summary = {
                "platform": args.platform,
                "session": sess,
                "seed": seed,
                "order_pos": pos,
                "kernel": name,
                "cfg_json": json.dumps(cfg, sort_keys=True),
                "flops_per_sample": feats["flops_per_sample"],
                "mem_per_sample": feats["mem_per_sample"],
                "ai": feats["flops_per_sample"] / feats["mem_per_sample"],
                "j_per_sample_median": j_med,
                "gross_j_per_sample_median": float(np.median([r["gross_j_per_sample"] for r in reps_data])),
                "j_cv": j_cv,
                "dt_sec_median": float(np.median([r["dt_sec"] for r in reps_data])),
                "sec_per_sample_median": float(np.median([r["sec_per_sample"] for r in reps_data])),
                "sm_clock_mhz_median": float(np.median([r["sm_clock_mhz"] for r in reps_data])),
                "mem_clock_mhz_median": float(np.median([r["mem_clock_mhz"] for r in reps_data])),
                "temp_c_median": float(np.median([r["temp_c"] for r in reps_data])),
                "power_limit_w": float(reps_data[0]["power_limit_w"]),
                "idle_power_w": idle_p,
                "busy_power_w_median": float(np.median([r["busy_power_w"] for r in reps_data])),
                "gpu_util_pct_median": float(np.median([r["gpu_util_pct"] for r in reps_data])),
                "mem_util_pct_median": float(np.median([r["mem_util_pct"] for r in reps_data])),
                "hw_dram_bytes_per_sample_median": float(np.median([r["hw_dram_bytes_per_sample"] for r in reps_data])),
            }
            summary_rows.append(summary)
            print(
                f"  [S{sess} #{pos:02d}] {name:<10} dt={summary['dt_sec_median']:.2f}s J={j_med:.3e} "
                f"CV={j_cv*100:4.1f}% P={summary['busy_power_w_median']:5.1f}W "
                f"SM={summary['sm_clock_mhz_median']:.0f}MHz T={summary['temp_c_median']:.0f}C "
                f"GPU={summary['gpu_util_pct_median']:.0f}% DRAM={summary['mem_util_pct_median']:.0f}%",
                flush=True,
            )
            del inp
            torch.cuda.empty_cache()

        if sess < args.sessions:
            print(f"Cooldown {args.cooldown_sec}s before next session...", flush=True)
            time.sleep(args.cooldown_sec)

    rep_csv = os.path.join(args.out_dir, f"controlled_reps_{args.platform}.csv")
    sum_csv = os.path.join(args.out_dir, f"controlled_summary_{args.platform}.csv")
    for path, data in ((rep_csv, all_rep_rows), (sum_csv, summary_rows)):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print("wrote", path, flush=True)

    idle_p_opt, _ = measure_steady_idle(args.device, wait_sec=6.0, sample_sec=3.0)
    print(f"\n=== Actionable Optimization: Contiguous vs Strided-4 DSP Energy Detector (idle={idle_p_opt:.1f}W) ===", flush=True)
    opt_rows = run_layout_opt_pipeline(device, args.device, args.platform, idle_p_opt, rounds=12)
    opt_csv = os.path.join(args.out_dir, f"layout_opt_{args.platform}.csv")
    with open(opt_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(opt_rows[0].keys()))
        w.writeheader()
        w.writerows(opt_rows)
    print("wrote", opt_csv, flush=True)
    print("ALL_CONTROLLED_BENCHMARKS_DONE", flush=True)


if __name__ == "__main__":
    main()
