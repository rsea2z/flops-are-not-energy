# FLOPs Are Not Energy: DSP Kernel Energy Benchmark (IEEE ICASSP 2027)

Official code, raw energy traces, deterministic merge/exclusion pipeline, and figure reproduction scripts for:

> **FLOPs Are Not Energy: Where FLOP-Based Energy Prediction Fails for DSP Kernels on CPU and GPU**  
> Junjie Liu, Jingnan Wang, Boqiang Zhang, Kunyu Li, Pan Yang, and Lichao Zhang

## Overview

This repository provides the complete benchmark suite and offline analysis pipeline evaluating nominal FLOP-based energy proxies across **18 DSP kernel families (20 variants)** and **4 hardware setups** (Laptop CPU `i7-11800H`, two `RTX A6000` servers, and an `RTX 4090`; **200 retained configurations**), including:

- **Deterministic merge & exclusion pipeline** (`scripts/rebuild_merged.py`, `measurements/raw/exclusion_report.json`) documenting every retained and censored configuration.
- **Same-nominal-FLOP layout & stride interventions**: interleaved CPU/GPU layout benchmarks and a **fixed-binary Triton** runtime-stride isolation benchmark (`scripts/run_triton_stride.py`).
- **Cross-setup transfer & intercept-only target calibration** (`scripts/transfer_experiment.py`, `scripts/intercept_calibration.py`): separates overall platform energy-scale shifts from irreducible FLOP-proxy error.
- **Controlled randomized-order multi-session telemetry & hardware-informed baseline** (`scripts/run_gpu_controlled.py`, `scripts/analyze_gpu_controlled.py`): logs 20 Hz NVML SM/memory clocks, temperature, power limit, and hardware DRAM-controller utilization across randomized execution orders, plus an interleaved layout-optimization case study.
- **One-command offline reproduction** (`reproduce_all.py`) regenerating all tables, bootstrap CIs, sensitivity audits, and figures directly from the released CSV traces.

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── reproduce_all.py                     # Offline end-to-end reproduction (no GPU required)
├── measurements/
│   ├── raw/                             # Main 4-setup sweeps, exclusions, layout & Triton stride CSVs
│   └── controlled/                      # Randomized-order multi-session telemetry & layout-opt CSVs
├── scripts/
│   ├── kernels.py                       # 18 DSP kernel families + analytic FLOP/byte formulas
│   ├── energy_backends.py               # Intel Power Gadget (CPU) & NVML (GPU) metering wrappers
│   ├── run_cpu.py                       # CPU benchmark runner
│   ├── run_gpu.py                       # GPU benchmark runner
│   ├── run_layout_interleaved.py        # Interleaved contiguous/strided benchmark
│   ├── run_layout_interleaved_multi.py  # Multi-kernel GPU interleaved stride-4 benchmark
│   ├── run_layout_stride_sweep.py       # CPU stride sweep (s in {2, 4, 8, 16})
│   ├── run_triton_stride.py             # Fixed-binary Triton runtime-stride benchmark
│   ├── run_gpu_controlled.py            # Randomized-order 3-session NVML telemetry + layout opt
│   ├── rebuild_merged.py                # Canonical pass-1/pass-2 merge & pre-fit exclusion rule
│   ├── analyze.py                       # Core metrics and log-linear predictors (P1-P4)
│   ├── analyze_extended.py              # LOO, LOKF, family-cluster bootstrap, nested-CV interaction
│   ├── audit_main.py                    # Main numeric audit & bootstrap CIs
│   ├── audit_sensitivity.py             # Censoring census, median-of-means, roofline & layout audits
│   ├── imputation_grid.py               # Censored-row imputation grid sensitivity analysis
│   ├── transfer_experiment.py           # Zero-shot cross-setup transfer (matched 37 configs)
│   ├── intercept_calibration.py         # Intercept-only target calibration (source slope fixed)
│   ├── regime_analysis.py               # AI / access-regime and per-family error breakdown
│   └── analyze_gpu_controlled.py        # Controlled telemetry, hardware-informed baseline & opt analysis
└── figures/
    ├── make_figures.py                  # Generates publication figures (Figs. 1-3, TrueType fonttype=42)
    └── *.pdf / *.png / *.json           # Generated figures and JSON audit summaries
```

## Quickstart: Offline Reproduction

Install the minimal offline dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
```

Reproduce every table, statistical audit, calibration analysis, and figure from the released raw traces:

```bash
python reproduce_all.py
```

Or run individual stages:

```bash
python scripts/rebuild_merged.py
python scripts/audit_main.py
python scripts/audit_sensitivity.py
python scripts/imputation_grid.py
python scripts/transfer_experiment.py
python scripts/intercept_calibration.py
python scripts/regime_analysis.py
python scripts/analyze_gpu_controlled.py
python figures/make_figures.py
```

## Running Live Hardware Measurements (Optional)

Live hardware measurement requires `torch` and `nvidia-ml-py` (`pynvml`) for NVIDIA GPUs (plus `triton` for the fixed-binary stride test), or Intel Power Gadget on Windows CPUs:

```bash
# Main GPU sweep
python scripts/run_gpu.py --platform a6000_gpu --device 0 --reps 7 --target-sec 3.0 \
  --out measurements/raw/new_gpu_run.csv

# Fixed-binary Triton stride isolation
python scripts/run_triton_stride.py --platform gpu_4090 --device 0 --strides 2,4,8 --rounds 12 \
  --out measurements/raw/new_triton_stride.csv

# Controlled 3-session randomized-order sweep with 20 Hz NVML clock/temp/power/DRAM telemetry
python scripts/run_gpu_controlled.py --platform a6000_gpu --device 0 \
  --sessions 3 --reps 5 --target-sec 3.0 --out-dir measurements/controlled
```

## Key Dataset & Protocol Conventions

- **Per-sample basis:** Each configuration normalizes nominal work and measured energy to one output/element unit $s_0$ (`samples_per_iter` in `scripts/kernels.py`): $F = F^{\mathrm{it}}/s_0$, $M = M^{\mathrm{it}}/s_0$, $E$ in J/sample.
- **Pre-fit exclusion rule:** A configuration is excluded if its preferred idle-subtracted median energy is $\le 0$ or if $\ge 50\%$ of repetitions are $\le 0$. Pass-2 (12 s window) replaces pass-1 when present. All excluded rows and pass-1/pass-2 raw traces are included in `measurements/raw/`.
- **Bootstrap settings:** Family-cluster bootstrap uses `seed=7` and `2,000` replicates.

## License

Released under the [MIT License](LICENSE).
