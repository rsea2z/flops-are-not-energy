"""DSP kernel definitions + analytic (algorithm-level) features."""
from __future__ import annotations

import math

import numpy as np

KERNELS = [
    "fft", "fir", "corr", "beamform", "beamform_T", "sparse", "conv1d",
    "dot", "dot_strided", "matmul", "matvec", "dct", "stft", "medfilt",
    "vadd", "reduce", "cumsum", "sort", "conv2d", "polyval",
]


def gen_inputs(name: str, cfg: dict, rng: np.random.Generator):
    n = cfg["n"]
    if name == "fft":
        b = cfg.get("batch", 1)
        return rng.standard_normal((b, n)) + 1j * rng.standard_normal((b, n))
    if name == "fir":
        return rng.standard_normal(n), rng.standard_normal(cfg["taps"])
    if name == "corr":
        return rng.standard_normal(n), rng.standard_normal(cfg["lag"])
    if name == "beamform":
        return rng.standard_normal((cfg["channels"], n)), rng.standard_normal(cfg["channels"])
    if name == "beamform_T":
        return rng.standard_normal((n, cfg["channels"])), rng.standard_normal(cfg["channels"])
    if name == "sparse":
        return rng.standard_normal(n), rng.standard_normal(cfg["taps"])
    if name == "conv1d":
        return rng.standard_normal(n), rng.standard_normal(cfg["kern"])
    if name == "dot":
        return rng.standard_normal(n), rng.standard_normal(n)
    if name == "dot_strided":
        return rng.standard_normal(4 * n), rng.standard_normal(n)
    if name == "matmul":
        return rng.standard_normal((n, n)), rng.standard_normal((n, n))
    if name == "matvec":
        return rng.standard_normal((n, n)), rng.standard_normal(n)
    if name == "dct":
        return rng.standard_normal(n)
    if name == "stft":
        return rng.standard_normal(n)
    if name == "medfilt":
        return rng.standard_normal(n)
    if name == "vadd":
        return rng.standard_normal(n)
    if name == "reduce":
        return rng.standard_normal(n)
    if name == "cumsum":
        return rng.standard_normal(n)
    if name == "sort":
        return rng.standard_normal(n)
    if name == "conv2d":
        h = cfg.get("h", n)
        return rng.standard_normal((h, n)), rng.standard_normal((cfg["kern"], cfg["kern"]))
    if name == "polyval":
        return rng.standard_normal(n), rng.standard_normal(cfg["deg"] + 1)
    raise ValueError(name)


def run_cpu(name: str, cfg: dict, inputs, iters: int):
    if name == "fft":
        x = inputs
        for _ in range(iters):
            np.fft.fft(x, axis=-1)
    elif name == "fir":
        x, h = inputs
        for _ in range(iters):
            np.convolve(x, h, mode="same")
    elif name == "corr":
        x, h = inputs
        for _ in range(iters):
            np.correlate(x, h, mode="valid")
    elif name == "beamform":
        x, w = inputs
        for _ in range(iters):
            np.einsum("m,ml->l", w, x)
    elif name == "beamform_T":
        x, w = inputs  # x: (n, m), column-major-style access
        for _ in range(iters):
            np.einsum("lm,m->l", x, w)
    elif name == "sparse":
        x, h = inputs
        stride = cfg["stride"]
        taps = cfg["taps"]
        for _ in range(iters):
            v = np.lib.stride_tricks.sliding_window_view(x, taps)[::stride]
            np.einsum("tk,k->t", v, h)
    elif name == "conv1d":
        x, w = inputs
        kern = cfg["kern"]
        for _ in range(iters):
            v = np.lib.stride_tricks.sliding_window_view(x, kern)
            np.dot(v, w)
    elif name == "dot":
        x, h = inputs
        for _ in range(iters):
            np.dot(x, h)
    elif name == "dot_strided":
        xbig, h = inputs
        for _ in range(iters):
            np.dot(xbig[::4], h)
    elif name == "matmul":
        a, b = inputs
        for _ in range(iters):
            np.matmul(a, b)
    elif name == "matvec":
        a, x = inputs
        for _ in range(iters):
            np.dot(a, x)
    elif name == "dct":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        n = len(x)
        k = np.arange(n)
        for _ in range(iters):
            v = np.concatenate([x, x[::-1]])
            vf = np.fft.fft(v)[:n].real
            vf *= 2.0 * np.cos(np.pi * k / (2.0 * n))
            np.ascontiguousarray(vf)
    elif name == "stft":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        f, h = cfg["frame"], cfg["hop"]
        frames = np.lib.stride_tricks.sliding_window_view(x, f)[::h]
        win = np.hanning(f)
        for _ in range(iters):
            np.fft.fft(frames * win)
    elif name == "medfilt":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        k = cfg["kern"]
        v = np.lib.stride_tricks.sliding_window_view(x, k)
        for _ in range(iters):
            np.median(v, axis=-1)
    elif name == "vadd":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        for _ in range(iters):
            np.add(x, 1.0, out=x)
    elif name == "reduce":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        for _ in range(iters):
            np.sum(x)
    elif name == "cumsum":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        for _ in range(iters):
            np.cumsum(x, out=x)
    elif name == "sort":
        x = inputs if not isinstance(inputs, tuple) else inputs[0]
        for _ in range(iters):
            np.sort(x)
    elif name == "conv2d":
        img, w = inputs
        k = cfg["kern"]
        v = np.lib.stride_tricks.sliding_window_view(img, (k, k))
        for _ in range(iters):
            np.einsum("hwkj,jk->hw", v, w)
    elif name == "polyval":
        x, c = inputs
        for _ in range(iters):
            y = np.full_like(x, c[0])
            for ci in c[1:]:
                y = y * x + ci
    else:
        raise ValueError(name)


def samples_per_iter(name: str, cfg: dict) -> int:
    if name == "fft":
        return cfg.get("batch", 1) * cfg["n"]
    if name == "fir":
        return cfg["n"]
    if name == "corr":
        return cfg["n"] - cfg["lag"] + 1
    if name == "beamform":
        return cfg["n"]
    if name == "beamform_T":
        return cfg["n"]
    if name == "sparse":
        return cfg["n"] // cfg["stride"] - cfg["taps"] + 1
    if name == "conv1d":
        return cfg["n"] - cfg["kern"] + 1
    if name == "dot":
        return cfg["n"]
    if name == "dot_strided":
        return cfg["n"]
    if name == "matmul":
        return cfg["n"] * cfg["n"]
    if name == "matvec":
        return cfg["n"]
    if name == "dct":
        return cfg["n"]
    if name == "stft":
        return cfg["n"]
    if name == "medfilt":
        return cfg["n"] - cfg["kern"] + 1
    if name == "vadd":
        return cfg["n"]
    if name == "reduce":
        return cfg["n"]
    if name == "cumsum":
        return cfg["n"]
    if name == "sort":
        return cfg["n"]
    if name == "conv2d":
        h = cfg.get("h", cfg["n"])
        return (h - cfg["kern"] + 1) * (cfg["n"] - cfg["kern"] + 1)
    if name == "polyval":
        return cfg["n"]
    raise ValueError(name)


def platform_cache_bytes(platform: str) -> float:
    # L3 for CPU, L2 for GPU
    return {
        "laptop_cpu": 24.0 * 1024 * 1024,  # 24 MB L3
        "a6000_gpu": 6.0 * 1024 * 1024,
        "a6000_gpu2": 6.0 * 1024 * 1024,
        "gpu_4090": 72.0 * 1024 * 1024,  # 72 MB L2
        "laptop_gpu": 4.0 * 1024 * 1024,
        "xeon_cpu": 54.0 * 1024 * 1024,
    }[platform]


def features(name: str, cfg: dict, platform: str) -> dict:
    sp = samples_per_iter(name, cfg)
    if name == "fft":
        b = cfg.get("batch", 1)
        n = cfg["n"]
        flops = 5.0 * b * n * math.log2(n)
        mem = 32.0 * b * n
        ws = 32.0 * b * n
        scale = math.log2(n)
    elif name == "fir":
        n, t = cfg["n"], cfg["taps"]
        flops = 2.0 * n * t
        mem = 16.0 * n + 8.0 * t
        ws = 16.0 * n
        scale = math.log2(t)
    elif name == "corr":
        n, l = cfg["n"], cfg["lag"]
        cnt = n - l + 1
        flops = 2.0 * cnt * l
        mem = 16.0 * n
        ws = 16.0 * n
        scale = math.log2(l)
    elif name == "beamform":
        m, n = cfg["channels"], cfg["n"]
        flops = 2.0 * m * n
        mem = 8.0 * m * n + 8.0 * n
        ws = 8.0 * m * n
        scale = math.log2(m)
    elif name == "beamform_T":
        m, n = cfg["channels"], cfg["n"]
        flops = 2.0 * m * n
        mem = 8.0 * m * n + 8.0 * n
        ws = 8.0 * m * n
        scale = math.log2(m)
    elif name == "sparse":
        n, t, s = cfg["n"], cfg["taps"], cfg["stride"]
        cnt = n // s - t + 1
        flops = 2.0 * cnt * t
        mem = 8.0 * cnt * t + 8.0 * n
        ws = 8.0 * n
        scale = math.log2(t)
    elif name == "conv1d":
        n, k = cfg["n"], cfg["kern"]
        cnt = n - k + 1
        flops = 2.0 * cnt * k
        mem = 8.0 * cnt * k + 8.0 * n
        ws = 8.0 * n
        scale = math.log2(k)
    elif name == "dot":
        n = cfg["n"]
        flops = 2.0 * n
        mem = 16.0 * n
        ws = 16.0 * n
        scale = math.log2(n)
    elif name == "dot_strided":
        n = cfg["n"]
        flops = 2.0 * n
        mem = 16.0 * n
        ws = 32.0 * n  # strided span touched in memory (input buffer is 4n doubles)
        scale = math.log2(n)
    elif name == "matmul":
        n = cfg["n"]
        flops = 2.0 * n**3
        mem = 24.0 * n**2
        ws = 24.0 * n**2
        scale = math.log2(n)
    elif name == "matvec":
        n = cfg["n"]
        flops = 2.0 * n**2
        mem = 8.0 * n**2 + 16.0 * n
        ws = 8.0 * n**2
        scale = math.log2(n)
    elif name == "dct":
        n = cfg["n"]
        flops = 5.0 * n * math.log2(n)
        mem = 16.0 * n
        ws = 16.0 * n
        scale = math.log2(n)
    elif name == "stft":
        n = cfg["n"]
        f, h = cfg["frame"], cfg["hop"]
        frames = (n - f) // h + 1
        flops = 5.0 * frames * f * math.log2(f)
        mem = 8.0 * n + 24.0 * frames * f
        ws = 8.0 * n + 16.0 * frames * f
        scale = math.log2(n)
    elif name == "medfilt":
        n, k = cfg["n"], cfg["kern"]
        flops = 2.0 * n * k * math.log2(k)
        mem = 8.0 * n * k + 8.0 * n
        ws = 8.0 * n * k
        scale = math.log2(k)
    elif name == "vadd":
        n = cfg["n"]
        flops = n
        mem = 16.0 * n
        ws = 16.0 * n
        scale = math.log2(n)
    elif name == "reduce":
        n = cfg["n"]
        flops = n
        mem = 8.0 * n
        ws = 8.0 * n
        scale = math.log2(n)
    elif name == "cumsum":
        n = cfg["n"]
        flops = n
        mem = 16.0 * n
        ws = 16.0 * n
        scale = math.log2(n)
    elif name == "sort":
        n = cfg["n"]
        flops = 2.0 * n * math.log2(n)
        mem = 8.0 * n
        ws = 8.0 * n
        scale = math.log2(n)
    elif name == "conv2d":
        h = cfg.get("h", cfg["n"])
        n, k = cfg["n"], cfg["kern"]
        cnt = (h - k + 1) * (n - k + 1)
        flops = 2.0 * cnt * k * k
        mem = 8.0 * h * n + 8.0 * cnt + 8.0 * k * k
        ws = 8.0 * h * n
        scale = math.log2(k)
    elif name == "polyval":
        n, d = cfg["n"], cfg["deg"]
        flops = 2.0 * n * d
        mem = 16.0 * n + 8.0 * (d + 1)
        ws = 16.0 * n
        scale = math.log2(d)
    else:
        raise ValueError(name)

    return {
        "flops": flops,
        "mem_bytes": mem,
        "ws_bytes": ws,
        "cache_ratio": ws / platform_cache_bytes(platform),
        "scale": scale,
        "flops_per_sample": flops / sp,
        "mem_per_sample": mem / sp,
        "samples_per_iter": sp,
    }


def build_configs() -> dict:
    return {
        "fft": [{"n": n, "batch": 256} for n in (256, 512, 1024, 2048, 4096, 8192)],
        "fir": [{"n": 1 << 20, "taps": t} for t in (16, 64, 256)],
        "corr": [{"n": 1 << 20, "lag": l} for l in (64, 512)],
        "beamform": [{"channels": m, "n": 1 << 18} for m in (8, 32)],
        "beamform_T": [{"channels": m, "n": 1 << 18} for m in (8, 32)],
        "sparse": [{"n": 1 << 20, "taps": 64, "stride": s} for s in (4, 16)],
        "conv1d": [{"n": 1 << 20, "kern": k} for k in (16, 64)],
        "dot": [{"n": 1 << 20}],
        "dot_strided": [{"n": 1 << 20}],
        "matmul": [{"n": n} for n in (64, 128, 256, 512)],
        "matvec": [{"n": n} for n in (512, 2048)],
        "dct": [{"n": n} for n in (4096, 16384, 65536)],
        "stft": [
            {"n": 1 << 18, "frame": 256, "hop": 128},
            {"n": 1 << 18, "frame": 1024, "hop": 512},
            {"n": 1 << 20, "frame": 256, "hop": 128},
        ],
        "medfilt": [{"n": 1 << 18, "kern": k} for k in (7, 31, 127)],
        "vadd": [{"n": n} for n in (1 << 22, 1 << 24)],
        "reduce": [{"n": n} for n in (1 << 24, 1 << 26)],
        "cumsum": [{"n": n} for n in (1 << 20, 1 << 22)],
        "sort": [{"n": n} for n in (1 << 18, 1 << 20)],
        "conv2d": [
            {"n": 128, "kern": 3},
            {"n": 256, "kern": 3},
            {"n": 256, "kern": 7},
        ],
        "polyval": [{"n": 1 << 18, "deg": d} for d in (8, 64)],
    }
