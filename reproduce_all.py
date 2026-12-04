"""One-command offline reproduction of all tables, audits, and figures from raw CSV traces.

Does not require a GPU; runs strictly on the released measurements/raw/ and
measurements/controlled/ CSV traces.
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("1. Rebuild merged CSVs & exclusion reports", [sys.executable, "scripts/rebuild_merged.py"]),
    ("2. Main numeric & bootstrap audit (all 4 setups + matched 37 configs)", [sys.executable, "scripts/audit_main.py"]),
    ("3. Censoring, MOM & layout sensitivity audit", [sys.executable, "scripts/audit_sensitivity.py"]),
    ("4. Censored imputation-grid sensitivity", [sys.executable, "scripts/imputation_grid.py"]),
    ("5. Zero-shot cross-setup transfer", [sys.executable, "scripts/transfer_experiment.py"]),
    ("6. Intercept-only target calibration", [sys.executable, "scripts/intercept_calibration.py"]),
    ("7. AI / access-regime failure breakdown", [sys.executable, "scripts/regime_analysis.py"]),
    ("8. Controlled randomized-order & telemetry analysis", [sys.executable, "scripts/analyze_gpu_controlled.py"]),
    ("9. Publication figures (Figs. 1-3)", [sys.executable, "figures/make_figures.py"]),
]


def main():
    for label, cmd in STEPS:
        print(f"\n=== {label} ===", flush=True)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            raise SystemExit(f"Step failed ({res.returncode}): {label}")
    print("\nALL REPRODUCTION STEPS PASSED.")


if __name__ == "__main__":
    main()
