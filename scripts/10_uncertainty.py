"""Task 10 -- Uncertainty quantification via MC-Dropout.

Loads the trained checkpoint and the saved (already-scaled) test inputs,
runs MC_PASSES stochastic forward passes with dropout active, and reports
mean prediction, predictive std, and empirical coverage of the
+/-1/2/3-sigma bands. If the +/-2-sigma coverage is far from ~95% the
uncertainty is mis-calibrated -- say so honestly in the paper.

Saves outputs/artifacts/uq.npz and outputs/tables/uq_coverage.*
(fig12 comes from scripts/11_figures.py).
"""
import argparse

import numpy as np
import pandas as pd
import torch

from _common import ROOT  # noqa: F401
import config as C
from src.hftm.evaluate import save_table
from src.hftm.models import PhysicsTBNN
from src.hftm.train import load_preds, save_preds
from src.hftm.uncertainty import coverage, mc_dropout_predict


def run(args):
    a = load_preds("pinn")
    X, yt = a["X_test"], a["y_true"]
    basis, k = a["basis_test"], a["k_test"]

    model = PhysicsTBNN(n_features=X.shape[1])
    state = torch.load(C.CKPT / "pinn_best.pt", map_location="cpu")
    model.load_state_dict(state)

    n = len(X)
    if args.max_points and n > args.max_points:
        idx = np.random.default_rng(0).choice(n, args.max_points,
                                              replace=False)
        X, yt, basis, k = X[idx], yt[idx], basis[idx], k[idx]
        print(f"(subsampled UQ to {len(X):,} test points)")

    print(f"Running {args.passes or C.MC_PASSES} MC-Dropout passes on "
          f"{len(X):,} points ...")
    mu, sd = mc_dropout_predict(model, X, T=args.passes, basis=basis, k=k)

    cov = pd.DataFrame({f"{s} sigma": coverage(yt, mu, sd, s)
                        for s in (1.0, 2.0, 3.0)}, index=C.COMPONENTS)
    cov.loc["Overall"] = [coverage(yt.ravel()[:, None],
                                   mu.ravel()[:, None],
                                   sd.ravel()[:, None], s)[0]
                          for s in (1.0, 2.0, 3.0)]
    print("\nEmpirical coverage (% inside +/- n sigma; Gaussian ideal: "
          "68.3 / 95.4 / 99.7):\n", cov.round(1), sep="")
    save_table(cov, "uq_coverage", float_fmt="%.1f",
               caption="MC-Dropout empirical coverage on the test set. "
                       "Deviation from the Gaussian ideal indicates "
                       "mis-calibration.")

    save_preds("uq", y_true=yt, mean=mu.astype("float32"),
               std=sd.astype("float32"))
    two = float(cov.loc["Overall", "2.0 sigma"])
    verdict = ("well-calibrated" if 90 <= two <= 98 else
               "over-confident (bands too narrow)" if two < 90 else
               "under-confident (bands too wide)")
    print(f"\n+/-2-sigma overall coverage = {two:.1f}% -> {verdict}. "
          "State this verdict verbatim in the paper.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=None)
    ap.add_argument("--max-points", type=int, default=200_000)
    run(ap.parse_args())
