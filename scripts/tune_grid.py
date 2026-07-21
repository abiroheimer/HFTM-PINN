"""Optional -- hyperparameter tuning grid (faculty question: 'how were
hyperparameters chosen?').

Runs a coarse grid over lr x batch x lambda_phys x lambda_real on a
row-subsample with short training, ranked by validation total loss.
The full grid is 3*3*3*3 = 81 short runs -- run it on a GPU (Kaggle/
Colab) or shrink it with --grid small. Even without running it, the
procedure itself is what the paper needs to state; it is already written
into outputs/tables/hyperparameters.json by scripts/03.

Saves outputs/tables/tuning_grid.csv sorted by val loss.
"""
import argparse
import itertools

import pandas as pd

import numpy as np

from _common import prepare
import config as C
from src.hftm import features as F
from src.hftm.losses import CompositeLoss
from src.hftm.models import PhysicsTBNN
from src.hftm.pinn_tb import make_ptb_loaders, train_ptb
from src.hftm.train import get_device, set_seed

FULL = dict(lr=[1e-2, 1e-3, 1e-4], batch=[256, 512, 1024],
            lp=[0.05, 0.1, 0.5], lreal=[0.01, 0.05, 0.1])
SMALL = dict(lr=[1e-3, 1e-4], batch=[512], lp=[0.1, 0.5], lreal=[0.05])


def run(args):
    grid = SMALL if args.grid == "small" else FULL
    b = prepare(feature_set="invariant", quick=True,
                quick_cap=(60_000, 20_000, 1_000))
    df = b["df"]
    m_tr, m_va, _ = b["masks"]
    _, basis = F.pope_bases_and_invariants(df)
    k_rans = np.maximum(df[C.K_COL].to_numpy(), 0.0)
    B_tr, B_va = basis[m_tr], basis[m_va]
    k_tr, k_va = k_rans[m_tr], k_rans[m_va]

    rows = []
    combos = list(itertools.product(grid["lr"], grid["batch"], grid["lp"],
                                    grid["lreal"]))
    print(f"{len(combos)} configurations x {args.epochs} epochs each")
    for i, (lr, bs, lp, lreal) in enumerate(combos, 1):
        set_seed(C.TRAIN.seed)
        model = PhysicsTBNN(n_features=b["X_tr"].shape[1])
        loss = CompositeLoss(b["scaler_y"].mean_, b["scaler_y"].scale_,
                             b["norms"], get_device(),
                             lambda_phys=lp, lambda_real=lreal)
        tr, va = make_ptb_loaders(b["X_tr"], B_tr, k_tr, b["y_tr_s"],
                                  b["X_va"], B_va, k_va, b["y_va_s"],
                                  batch=bs)
        _, h = train_ptb(model, loss, tr, va,
                         b["scaler_y"].mean_, b["scaler_y"].scale_,
                         epochs=args.epochs, lr=lr,
                         verbose=False, tag="tune_tmp")
        rows.append(dict(lr=lr, batch=bs, lambda_phys=lp,
                         lambda_real=lreal, val_total=min(h["val_total"])))
        print(f"[{i}/{len(combos)}] lr={lr} bs={bs} lp={lp} lreal={lreal} "
              f"-> val={rows[-1]['val_total']:.4f}")
    df = pd.DataFrame(rows).sort_values("val_total")
    df.to_csv(C.TAB / "tuning_grid.csv", index=False)
    print("\nBest configurations:\n", df.head(8), sep="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="small", choices=["small", "full"])
    ap.add_argument("--epochs", type=int, default=8)
    run(ap.parse_args())
