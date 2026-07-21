"""Run the entire pipeline in order.

  python run_all.py --quick    # ~10-20 min smoke test (NOT paper numbers)
  python run_all.py            # full run (hours on CPU; use a GPU)

Individual steps can always be (re)run on their own, e.g.
  python scripts/03_train_pinn.py --epochs 50
Steps that only read artifacts (07, 09, 11, 12) are fast and rerunnable.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUICK_OK = {"03", "04", "05", "06", "08", "13"}   # steps with a --quick flag

STEPS = [
    ("00_validate_data.py", []),
    ("01_dataset_table.py", []),
    ("02_features.py", []),
    ("03_train_pinn.py", []),
    ("04_ablation.py", []),
    ("05_tbnn.py", []),
    ("06_ml_baselines.py", []),
    ("07_realizability.py", []),
    ("08_tau23.py", []),
    ("09_per_case.py", []),
    ("10_uncertainty.py", []),
    ("11_figures.py", []),
    ("12_cost.py", []),
    ("13_shap.py", []),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="tiny subsets + few epochs; verifies the pipeline "
                         "end-to-end but numbers are meaningless")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override epochs for all training steps")
    ap.add_argument("--from-step", default="00",
                    help="resume from step number, e.g. --from-step 07")
    a = ap.parse_args()

    t0 = time.perf_counter()
    for script, extra in STEPS:
        num = script[:2]
        if num < a.from_step:
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / script), *extra]
        if a.quick and num in QUICK_OK:
            cmd.append("--quick")
        if a.epochs and num in {"03", "04", "05", "08"}:
            cmd += ["--epochs", str(a.epochs)]
        print(f"\n{'=' * 70}\n>>> {' '.join(cmd[1:])}\n{'=' * 70}")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            sys.exit(f"\nStep {script} FAILED (exit {r.returncode}). Fix "
                     f"and resume with: python run_all.py --from-step {num}")
    mins = (time.perf_counter() - t0) / 60
    print(f"\nAll steps finished in {mins:.1f} min.")
    print("Deliverables: outputs/figures, outputs/tables, paper/*.md")
    print("Open CHECKLIST.md for the task-by-task mapping and the "
          "remaining manual items.")


if __name__ == "__main__":
    main()
