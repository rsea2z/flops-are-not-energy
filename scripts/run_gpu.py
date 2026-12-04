"""GPU energy benchmark runner (torch kernels + pynvml power integration)."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from kernels import build_configs, features, gen_inputs, samples_per_iter


class PynvmlMeter:
    """Power sampling via a pynvml subprocess (immune to GIL starvation, no pipe buffering)."""

    def __init__(self, interval=0.05, count=200, device=0):
        self.interval = interval
        self.count = count
        self.device = device
        self.rows = []
        self.proc = None
        self.reader = None

    def start(self):
        self.rows = []
        code = (
            "import pynvml,time,sys\n"
            "pynvml.nvmlInit()\n"
            f"h=pynvml.nvmlDeviceGetHandleByIndex({self.device})\n"
            f"for _ in range({self.count}):\n"
            "    print('%.6f %.3f' % (time.time(), pynvml.nvmlDeviceGetPowerUsage(h)/1000.0), flush=True)\n"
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
            if len(parts) >= 2:
                try:
                    self.rows.append((float(parts[0]), float(parts[1])))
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

    def powers_between(self, t0, t1):
        return [p for t, p in self.rows if t0 <= t <= t1]


def gpu_inputs(name, cfg, rng, device):
    cpu_inputs = gen_inputs(name, cfg, rng)
    if name == "fft":
        return torch.from_numpy(np.ascontiguousarray(cpu_inputs)).to(device)
    if name in ("fir", "corr", "sparse"):
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name == "beamform":
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name == "beamform_T":
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name == "conv1d":
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name in ("dot", "dot_strided"):
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name in ("matmul", "matvec", "conv2d", "polyval"):
        return tuple(torch.from_numpy(np.ascontiguousarray(a)).to(device) for a in cpu_inputs)
    if name in ("dct", "stft", "medfilt", "vadd", "reduce", "cumsum", "sort"):
        return torch.from_numpy(np.ascontiguousarray(cpu_inputs)).to(device)
    raise ValueError(name)


def run_gpu(name, cfg, inputs, iters):
    if name == "fft":
        x = inputs
        for _ in range(iters):
            torch.fft.fft(x)
    elif name == "fir":
        x, h = inputs
        t = cfg["taps"]
        h = h.view(1, 1, -1)
        for _ in range(iters):
            y = F.conv1d(x.view(1, 1, -1), h, padding=t // 2)
            y[0, 0, : cfg["n"]]
    elif name == "corr":
        x, h = inputs
        l = cfg["lag"]
        h = h.view(1, 1, -1).flip(-1)
        for _ in range(iters):
            F.conv1d(x.view(1, 1, -1), h, padding=l - 1)
    elif name == "sparse":
        x, h = inputs
        s, t = cfg["stride"], cfg["taps"]
        sp = samples_per_iter("sparse", cfg)
        v = x.unfold(0, t, s)
        for _ in range(iters):
            torch.einsum("tk,k->t", v, h)[:sp]
    elif name == "beamform":
        x, w = inputs
        for _ in range(iters):
            torch.einsum("m,ml->l", w, x)
    elif name == "beamform_T":
        x, w = inputs  # x: (n, m)
        for _ in range(iters):
            torch.einsum("lm,m->l", x, w)
    elif name == "conv1d":
        x, w = inputs
        k = cfg["kern"]
        w = w.view(1, 1, k)
        for _ in range(iters):
            y = F.conv1d(x.view(1, 1, -1), w, padding=k // 2)
            y[0, 0, : cfg["n"]]
    elif name == "dot":
        x, h = inputs
        for _ in range(iters):
            torch.dot(x, h)
    elif name == "dot_strided":
        xbig, h = inputs
        for _ in range(iters):
            torch.dot(xbig[::4], h)
    elif name == "matmul":
        a, b = inputs
        for _ in range(iters):
            torch.matmul(a, b)
    elif name == "matvec":
        a, x = inputs
        for _ in range(iters):
            torch.mv(a, x)
    elif name == "dct":
        x = inputs
        n = x.shape[0]
        k = torch.arange(n, device=x.device, dtype=x.dtype)
        cos = (2.0 * torch.cos(torch.pi * k / (2.0 * n))).contiguous()
        for _ in range(iters):
            v = torch.cat([x, x.flip(0)])
            vf = torch.fft.fft(v)[:n].real
            vf.mul_(cos)
    elif name == "stft":
        x = inputs
        f, h = cfg["frame"], cfg["hop"]
        win = torch.hann_window(f, device=x.device, dtype=x.dtype)
        frames = x.unfold(0, f, h)
        for _ in range(iters):
            torch.fft.fft(frames * win)
    elif name == "medfilt":
        x = inputs
        k = cfg["kern"]
        v = x.unfold(0, k, 1)
        for _ in range(iters):
            v.median(dim=-1)
    elif name == "vadd":
        x = inputs
        for _ in range(iters):
            x.add_(1.0)
    elif name == "reduce":
        x = inputs
        for _ in range(iters):
            x.sum()
    elif name == "cumsum":
        x = inputs
        for _ in range(iters):
            x.cumsum_(0)
    elif name == "sort":
        x = inputs
        for _ in range(iters):
            torch.sort(x)
    elif name == "conv2d":
        img, w = inputs
        k = cfg["kern"]
        h = img.shape[0]
        w4 = w.view(1, 1, k, k)
        for _ in range(iters):
            y = F.conv2d(img.view(1, 1, h, img.shape[1]), w4)
            y[0, 0, : h - k + 1, : img.shape[1] - k + 1]
    elif name == "polyval":
        x, c = inputs
        for _ in range(iters):
            y = torch.full_like(x, c[0])
            for ci in c[1:]:
                y = y * x + ci
    else:
        raise ValueError(name)
    torch.cuda.synchronize()


def time_one_iter(name, cfg, inputs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_gpu(name, cfg, inputs, 1)
    return time.perf_counter() - t0


def choose_iters(name, cfg, inputs, target_s, max_iters=50000):
    run_gpu(name, cfg, inputs, 1)  # warmup: exclude first-call/context overhead
    torch.cuda.synchronize()
    dt = time_one_iter(name, cfg, inputs)
    if dt <= 0:
        return max_iters, dt
    return max(1, min(max_iters, int(round(target_s / dt)))), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="fft,fir,beamform,conv1d")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target-sec", type=float, default=3.0)
    ap.add_argument("--out", default="measurements/raw/a6000_gpu.csv")
    ap.add_argument("--platform", default="a6000_gpu")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--idle-sec", type=float, default=1.0)
    ap.add_argument("--fft-sizes", default="")
    ap.add_argument("--fft-batch", type=int, default=0)
    ap.add_argument("--beamform-channels", default="")
    ap.add_argument("--conv1d-kerns", default="")
    ap.add_argument("--fir-taps", default="")
    ap.add_argument("--max-iters", type=int, default=50000)
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    cfgs = build_configs()
    if args.fft_sizes:
        batch = args.fft_batch or 256
        cfgs["fft"] = [{"n": int(s), "batch": batch} for s in args.fft_sizes.split(",")]
    if args.beamform_channels:
        cfgs["beamform"] = [{"channels": int(m), "n": 1 << 18} for m in args.beamform_channels.split(",")]
    if args.conv1d_kerns:
        cfgs["conv1d"] = [{"n": 1 << 20, "kern": int(k)} for k in args.conv1d_kerns.split(",")]
    if args.fir_taps:
        cfgs["fir"] = [{"n": 1 << 20, "taps": int(t)} for t in args.fir_taps.split(",")]
    rng = np.random.default_rng(42)
    rows = []

    for name in args.kernels.split(","):
        for cfg in cfgs[name]:
            inputs = gpu_inputs(name, cfg, rng, device)
            iters, _ = choose_iters(name, cfg, inputs, args.target_sec, max_iters=args.max_iters)
            sp = samples_per_iter(name, cfg)
            feats = features(name, cfg, args.platform)
            rep_vals = []
            for _ in range(args.reps):
                meter = PynvmlMeter(
                    interval=0.05,
                    count=int((2 * args.idle_sec + args.target_sec + 1.0) / 0.05) + 20,
                    device=args.device,
                )
                meter.start()
                time.sleep(args.idle_sec)  # idle phase 1
                t_busy_start = time.time()
                run_gpu(name, cfg, inputs, iters)
                t_busy_end = time.time()
                time.sleep(args.idle_sec)  # idle phase 2
                meter.stop()

                idle_powers = [
                    p
                    for t, p in meter.rows
                    if t < t_busy_start or t > t_busy_end
                ]
                idle_p = float(np.median(idle_powers)) if idle_powers else 0.0
                busy_rows = [(t, p) for t, p in meter.rows if t_busy_start <= t <= t_busy_end]
                busy_e = 0.0
                for i in range(1, len(busy_rows)):
                    busy_e += (busy_rows[i][1] + busy_rows[i - 1][1]) / 2.0 * (
                        busy_rows[i][0] - busy_rows[i - 1][0]
                    )
                dt_busy = t_busy_end - t_busy_start
                net = busy_e - idle_p * dt_busy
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
