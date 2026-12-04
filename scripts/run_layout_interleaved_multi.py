"""Interleaved same-FLOP layout experiment on GPU across multiple memory-bound kernels.

For each kernel we compare a contiguous implementation against a stride-4 view of the
same effective number of elements.  The strided buffer is physically larger so that
the nominal FLOPs stay fixed while only the access pattern and memory span change.
Each round alternates the starting variant to cancel residual ordering bias, and all
rounds are paired against the contiguous baseline from the same session.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import threading
import time

import numpy as np
import torch


class PynvmlMeter:
    """A simple NVML power sampler in a subprocess."""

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
            stderr=subprocess.PIPE,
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
                err = self.proc.stderr.read() if self.proc.stderr else ""
                if err:
                    print("meter stderr:", err.strip(), flush=True)
            except Exception:
                pass
        if self.reader is not None:
            self.reader.join(timeout=2)


def make_buffers(kernel, n, stride, device):
    contig = torch.randn(n, device=device, dtype=torch.float32)
    if kernel == "dot":
        contig_h = torch.randn(n, device=device, dtype=torch.float32)
        strided_h = contig_h
        if stride == 1:
            return (contig, contig_h)
        strided = torch.randn(stride * n, device=device, dtype=torch.float32)
        return (strided[::stride], strided_h)
    if kernel == "vadd":
        if stride == 1:
            return (contig,)
        strided = torch.randn(stride * n, device=device, dtype=torch.float32)
        return (strided[::stride],)
    if kernel == "reduce":
        if stride == 1:
            return (contig,)
        strided = torch.randn(stride * n, device=device, dtype=torch.float32)
        return (strided[::stride],)
    raise ValueError(kernel)


def run_kernel(kernel, variant, buffers, iters):
    if kernel == "dot":
        x, h = buffers
        for _ in range(iters):
            torch.dot(x, h)
    elif kernel == "vadd":
        x, = buffers
        for _ in range(iters):
            x.add_(1.0)
    elif kernel == "reduce":
        x, = buffers
        for _ in range(iters):
            x.sum()
    else:
        raise ValueError(kernel)
    torch.cuda.synchronize()


def measure(kernel, variant, buffers, iters, idle_sec, target_sec, device):
    meter = PynvmlMeter(
        interval=0.05,
        count=int((2 * idle_sec + target_sec + 1.0) / 0.05) + 40,
        device=device.index if hasattr(device, "index") and device.index is not None else 0,
    )
    meter.start()
    time.sleep(idle_sec)
    t_b = time.time()
    run_kernel(kernel, variant, buffers, iters)
    t_e = time.time()
    time.sleep(idle_sec)
    meter.stop()

    if not meter.rows:
        print("warning: no power samples captured", flush=True)

    idle = [p for t, p in meter.rows if t < t_b or t > t_e]
    idle_p = float(np.median(idle)) if idle else 0.0
    busy = [(t, p) for t, p in meter.rows if t_b <= t <= t_e]
    e = 0.0
    for i in range(1, len(busy)):
        e += (busy[i][1] + busy[i - 1][1]) / 2.0 * (busy[i][0] - busy[i - 1][0])
    dt = t_e - t_b
    net = max(0.0, e - idle_p * dt)
    n = len(buffers[0]) if kernel != "dot" else len(buffers[0])
    return net / (iters * n), dt


def calibrate(kernel, variant, buffers, target_sec, device):
    run_kernel(kernel, variant, buffers, 1)
    t0 = time.perf_counter()
    run_kernel(kernel, variant, buffers, 1)
    dt = time.perf_counter() - t0
    return max(1, int(round(target_sec / dt)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="gpu_4090")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--kernels", default="dot,vadd,reduce")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--target-sec", type=float, default=2.0)
    ap.add_argument("--idle-sec", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n", type=int, default=1 << 24)
    ap.add_argument("--out", default="measurements/raw/layout_interleaved_multi.csv")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.manual_seed(7)
    kernels = args.kernels.split(",")
    buffers = {}
    iters = {}
    for kernel in kernels:
        buffers[kernel] = {
            "contig": make_buffers(kernel, args.n, 1, device),
            "strided": make_buffers(kernel, args.n, args.stride, device),
        }
        for variant in ("contig", "strided"):
            iters[(kernel, variant)] = calibrate(
                kernel, variant, buffers[kernel][variant], args.target_sec, device
            )

    print("iters:", iters, flush=True)
    rows = []
    for r in range(1, args.reps + 1):
        for kernel in kernels:
            first, second = (
                ("contig", "strided") if r % 2 == 1 else ("strided", "contig")
            )
            e1, _ = measure(
                kernel, first, buffers[kernel][first], iters[(kernel, first)],
                args.idle_sec, args.target_sec, device,
            )
            e2, _ = measure(
                kernel, second, buffers[kernel][second], iters[(kernel, second)],
                args.idle_sec, args.target_sec, device,
            )
            c = e1 if first == "contig" else e2
            s = e2 if first == "contig" else e1
            rows.append(
                {
                    "platform": args.platform,
                    "round": r,
                    "kernel": kernel,
                    "j_per_sample_contig": c,
                    "j_per_sample_strided": s,
                    "ratio_strided_over_contig": s / c if c > 0 else float("nan"),
                }
            )
            print(
                f"round {r} {kernel}: contig={c:.3e} strided={s:.3e} "
                f"ratio={s / c if c > 0 else float('nan'):.2f}",
                flush=True,
            )

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(7)
    for kernel in kernels:
        ratios = np.array(
            [x["ratio_strided_over_contig"] for x in rows if x["kernel"] == kernel]
        )
        boot = np.median(
            rng.choice(ratios, size=(20000, len(ratios)), replace=True), axis=1
        )
        print(
            f"{kernel}: median ratio={np.median(ratios):.2f} "
            f"round-bootstrap 95% CI=[{np.percentile(boot, 2.5):.2f},"
            f"{np.percentile(boot, 97.5):.2f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
