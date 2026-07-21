"""Task 4 -- Ablation study (the most important experiment).

Four conditions, IDENTICAL architecture and training budget:
  A  MLP_raw   : raw RANS features (23), data loss only
  B  MLP_inv   : 8 invariant features, data loss only        <- 'plain MLP'
  C  PINN_noRe : invariants + L_data + L_phys (no realizability)
  D  PINN_full : invariants + L_data + L_phys + L_real       <- our model

Saves outputs/tables/ablation_r2.{csv,md,tex} and
outputs/artifacts/ablation.npz (per-condition test predictions, reused by
the realizability analysis), plus per-condition loss histories.
"""
import argparse

import numpy as np

from _common import prepare
import config as C
from src.hftm.evaluate import r2_table, save_table
from src.hftm.losses import CompositeLoss
from src.hftm.models import PINNRegressor
from src.hftm.train import (get_device, make_loaders, predict, save_history,
                            save_preds, set_seed, train_model)

CONDITIONS = [
    ("A_MLP_raw", "raw", 0.0, 0.0),
    ("B_MLP_inv", "invariant", 0.0, 0.0),
    ("C_PINN_noReal", "invariant", None, 0.0),   # None -> config default 0.1
    ("D_PINN_full", "invariant", None, None),    # config defaults 0.1 / 0.05
]


def run(args):
    results, preds_store = {}, {}
    y_true = rans = None
    for tag, feats, lp, lr in CONDITIONS:
        print(f"\n===== Condition {tag} (features={feats}, "
              f"lambda_phys={lp if lp is not None else C.TRAIN.lambda_phys}, "
              f"lambda_real={lr if lr is not None else C.TRAIN.lambda_real}) "
              f"=====")
        set_seed(C.TRAIN.seed)
        b = prepare(feature_set=feats, quick=args.quick, verbose=False)
        y_true, rans = b["y_te_raw"], b["rans_te"]
        model = PINNRegressor(n_features=b["X_tr"].shape[1])
        loss = CompositeLoss(b["scaler_y"].mean_, b["scaler_y"].scale_,
                             b["norms"], get_device(),
                             lambda_phys=lp, lambda_real=lr)
        tr, va = make_loaders(b["X_tr"], b["y_tr_s"], b["X_va"], b["y_va_s"])
        model, hist = train_model(model, loss, tr, va, epochs=args.epochs,
                                  tag=f"abl_{tag}",
                                  ckpt_path=C.CKPT / f"abl_{tag}.pt",
                                  verbose=not args.quick)
        save_history(hist, f"abl_{tag}")
        yp = predict(model, b["X_te"], b["scaler_y"])
        preds_store[tag] = yp.astype("float32")
        results[tag] = yp

    table = r2_table(y_true, {"RANS": rans, **results})
    print("\nAblation R^2 table:\n", table.round(4), sep="")
    save_table(table, "ablation_r2",
               caption="Ablation study: component-wise $R^2$ on held-out "
                       "test cases. All neural conditions share the same "
                       "architecture and training budget.")
    save_preds("ablation", y_true=y_true, rans=rans, **preds_store)
    print("\nNext: python scripts/11_figures.py regenerates "
          "fig6_ablation_study.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    run(ap.parse_args())
