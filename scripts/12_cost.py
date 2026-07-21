"""Task 12 -- Computational cost comparison.

Measures what can be measured here (training wall-time from saved
histories, inference microseconds/sample on this machine, parameter
counts) and emits the LaTeX table with two placeholder rows -- RANS solve
and DNS -- that you must fill with values appropriate to your cases
(e.g. from McConkey et al. 2021 or your own OpenFOAM runs).

Saves outputs/tables/computational_cost.{csv,md,tex}.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from _common import ROOT  # noqa: F401
import config as C
from src.hftm.evaluate import save_table
from src.hftm.models import PhysicsTBNN
from src.hftm.train import load_history, load_preds


def pinn_row():
    a = load_preds("pinn")
    X = a["X_test"][:50_000]
    basis, k = a["basis_test"][:50_000], a["k_test"][:50_000]
    model = PhysicsTBNN(n_features=X.shape[1])
    model.load_state_dict(torch.load(C.CKPT / "pinn_best.pt",
                                     map_location="cpu"))
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        xb = torch.as_tensor(X, dtype=torch.float32)
        Bb = torch.as_tensor(basis, dtype=torch.float32)
        kb = torch.as_tensor(k[:, None], dtype=torch.float32)
        model(xb[:1024], Bb[:1024], kb[:1024])   # warm-up
        t0 = time.perf_counter()
        model(xb, Bb, kb)
        us = (time.perf_counter() - t0) / len(X) * 1e6
    train_s = load_history("pinn").get("train_seconds", float("nan"))
    return train_s, us, n_par


def run(args):
    rows = {}
    tr_s, us, n_par = pinn_row()
    rows["PINN (ours)"] = [f"{tr_s:,.0f}", f"{us:.1f}", f"{n_par:,}"]
    try:
        h = load_history("tbnn")
        rows["TBNN"] = [f"{h.get('train_seconds', float('nan')):,.0f}",
                        "--", "--"]
    except FileNotFoundError:
        pass
    try:
        t = load_preds("trees")
        rows["Random Forest"] = [f"{float(t['rf_train_seconds']):,.0f}",
                                 f"{float(t['rf_infer_us']):.1f}", "--"]
        rows["XGBoost"] = [f"{float(t['xgb_train_seconds']):,.0f}",
                           f"{float(t['xgb_infer_us']):.1f}", "--"]
    except FileNotFoundError:
        pass
    rows["RANS solve (per case)"] = ["[FILL: e.g. 5--30 CPU-min]", "n/a",
                                     "n/a"]
    rows["DNS (per case)"] = ["[FILL: order 10^4--10^6 CPU-h]", "n/a",
                              "n/a"]

    df = pd.DataFrame.from_dict(
        rows, orient="index",
        columns=["Training / solve time (s)", "Inference (us/sample)",
                 "Parameters"])
    dev = "GPU" if torch.cuda.is_available() else "CPU"
    print(f"\nComputational cost (inference measured on {dev} of this "
          f"machine):\n", df, sep="")
    save_table(df, "computational_cost", float_fmt="%s",
               caption="Computational cost. ML timings measured in this "
                       "work; CFD rows are order-of-magnitude estimates "
                       "for the dataset's cases -- replace the [FILL] "
                       "entries with sourced values. The trained PINN "
                       "evaluates a full RANS field in milliseconds, "
                       "versus hours--months for DNS.")
    print("\nRemember: hardware note for the paper -- record your actual "
          "CPU/GPU model in the Reproducibility statement.")


if __name__ == "__main__":
    run(argparse.ArgumentParser().parse_args())
