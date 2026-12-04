"""Fixed-kernel access-pattern isolation experiment (Triton).

One compiled kernel, one allocation, one grid: the only run-to-run difference is
the runtime scalar `stride` passed to the load address computation
(`do_not_specialize` prevents Triton from recompiling per stride value), so
dispatch path, instruction sequence, allocation footprint, and launch geometry
are held constant while only the memory access pattern varies.

Per stride s in {2, 4, 8, 16}: 12 interleaved rounds, alternating the starting
variant; NVML device power integrated over the kernel window with idle-window
subtraction, as in run_layout_interleaved_multi.py.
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
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["stride"])
def copy_kernel(x_ptr, y_ptr, n_elements, stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    v = tl.load(x_ptr + offs * stride, mask=mask)
    tl.store(y_ptr + offs, v, mask=mask)


class PynvmlMeter:
    def __init__(self, interval=0.05, count=400, device=0):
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
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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


def run_pass(x, y, n, stride, iters, BLOCK):
    grid = (triton.cdiv(n, BLOCK),)
    for _ in range(iters):
        copy_kernel[grid](x, y, n, stride, BLOCK=BLOCK)
    torch.cuda.synchronize()


def measure(x, y, n, stride, iters, idle_sec, device):
    meter = PynvmlMeter(
        interval=0.05,
        count=int((2 * idle_sec + 6.0) / 0.05) + 40,
        device=device.index if device.index is not None else 0)
    meter.start()
    time.sleep(idle_sec)
    t_b = time.time()
    run_pass(x, y, n, stride, iters, BLOCK=2048)
    t_e = time.time()
    time.sleep(idle_sec)
    meter.stop()

    idle = [p for t, p in meter.rows if t < t_b or t > t_e]
    idle_p = float(np.median(idle)) if idle else 0.0
    busy = [(t, p) for t, p in meter.rows if t_b <= t <= t_e]
    e = 0.0
    for i in range(1, len(busy)):
        e += (busy[i][1] + busy[i - 1][1]) / 2.0 * (busy[i][0] - busy[i - 1][0])
    dt = t_e - t_b
    net = max(0.0, e - idle_p * dt)
    return net / (iters * n), dt


def calibrate(x, y, n, stride, target_sec, device):
    run_pass(x, y, n, stride, 1, BLOCK=2048)
    t0 = time.perf_counter()
    run_pass(x, y, n, stride, 1, BLOCK=2048)
    dt = time.perf_counter() - t0
    return max(1, int(round(target_sec / max(dt, 1e-9))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", default="gpu_4090")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--strides", default="2,4,8")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--target-sec", type=float, default=3.0)
    ap.add_argument("--idle-sec", type=float, default=1.0)
    ap.add_argument("--n-log2", type=int, default=28)
    ap.add_argument("--out", default="measurements/raw/triton_stride.csv")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.manual_seed(7)
    n = 1 << args.n_log2
    strides = [int(s) for s in args.strides.split(",")]
    max_span = max(strides) * n
    x = torch.randn(max_span, device=device, dtype=torch.float32)
    y = torch.empty(n, device=device, dtype=torch.float32)

    iters = {s: calibrate(x, y, n, s, args.target_sec, device) for s in strides}
    contig_iters = calibrate(x, y, n, 1, args.target_sec, device)
    print("iters:", {1: contig_iters, **iters}, flush=True)

    rows = []
    for s in strides:
        for r in range(1, args.reps + 1):
            first, second = (("contig", s) if r % 2 == 1 else (s, "contig"))
            e1, _ = measure(x, y, n,
                            1 if first == "contig" else first,
                            contig_iters if first == "contig" else iters[first],
                            args.idle_sec, device)
            e2, _ = measure(x, y, n,
                            1 if second == "contig" else second,
                            contig_iters if second == "contig" else iters[second],
                            args.idle_sec, device)
            c = e1 if first == "contig" else e2
            st = e2 if first == "contig" else e1
            ratio = st / c if c > 0 else float("nan")
            rows.append({"platform": args.platform, "stride": s, "round": r,
                         "j_per_sample_contig": c, "j_per_sample_strided": st,
                         "ratio_strided_over_contig": ratio})
            print(f"stride {s} round {r}: contig={c:.3e} strided={st:.3e} "
                  f"ratio={ratio:.2f}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rng = np.random.default_rng(7)
    for s in strides:
        ratios = np.array([x["ratio_strided_over_contig"] for x in rows
                           if x["stride"] == s])
        boot = np.median(rng.choice(ratios, size=(20000, len(ratios)),
                                    replace=True), axis=1)
        print(f"stride {s}: median ratio={np.median(ratios):.2f} "
              f"round-bootstrap 95% CI=[{np.percentile(boot, 2.5):.2f},"
              f"{np.percentile(boot, 97.5):.2f}]", flush=True)


if __name__ == "__main__":
    main()
