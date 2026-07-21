"""Task 3 -- Train the flagship PINN and document everything.

ARCHITECTURE NOTE (read paper/architecture_fix_note.md for the full story):
this trains PhysicsTBNN -- the exact master-prompt trunk (6 hidden layers
[256,256,256,128,128,64], GELU, LayerNorm, dropout 0.1, Xavier-normal) but
with a Pope tensor-basis reconstruction head instead of a direct 6-component
output. A direct-regression head cannot resolve tensor orientation from
rotation-invariant scalars alone (two flow states with identical invariants
can require opposite-sign stress components); the tensor basis fixes this
while keeping the mapping fully rotation-invariant. This is why results
here are far better than a naive "invariants -> raw components" MLP (see
ablation conditions B/C/D in scripts/04_ablation.py, which intentionally
keep the old direct-regression head to document that failure mode).

Saves:
  outputs/tables/model_summary.txt          exact architecture + param count
  outputs/tables/hyperparameters.json       every training setting (Task 3)
  outputs/artifacts/pinn.npz                test predictions + metadata
  outputs/artifacts/pinn_history.json       train AND validation loss curves
  outputs/checkpoints/pinn_best.pt          best-validation weights
  outputs/tables/pinn_vs_rans_r2.{csv,md,tex}

Flags:
  --quick            tiny subsample + few epochs (smoke test only)
  --epochs N         override epochs
  --split ood        out-of-distribution split (hold out one geometry)
  --ood-prefix PHLL  which geometry to hold out
  --tag NAME         artifact name (default 'pinn'; use 'pinn_ood' for OOD)
  --w23 W            data-loss weight on tau_23 (Task 8 uses 10)
"""
import argparse
import dataclasses
import json

import numpy as np

from _common import prepare
import config as C
from src.hftm import features as F
from src.hftm.evaluate import r2_table, save_table
from src.hftm.losses import CompositeLoss
from src.hftm.models import PhysicsTBNN, model_summary
from src.hftm.pinn_tb import make_ptb_loaders, predict_ptb, train_ptb
from src.hftm.train import get_device, save_history, save_preds, set_seed


def run(args):
    set_seed(C.TRAIN.seed)
    b = prepare(feature_set="invariant", split=args.split,
                ood_prefix=args.ood_prefix, quick=args.quick)

    # Tensor basis + RANS k needed for the reconstruction head. Sliced with
    # the SAME boolean masks _common.prepare used for X/y, so rows align
    # exactly (masks already reflect --quick subsampling if requested).
    df = b["df"]
    m_tr, m_va, m_te = b["masks"]
    lam, basis = F.pope_bases_and_invariants(df)
    k_rans = np.maximum(df[C.K_COL].to_numpy(), 0.0)
    B_tr, B_va, B_te = basis[m_tr], basis[m_va], basis[m_te]
    k_tr, k_va, k_te = k_rans[m_tr], k_rans[m_va], k_rans[m_te]

    model = PhysicsTBNN(n_features=b["X_tr"].shape[1])
    summary = model_summary(model.trunk, b["X_tr"].shape[1])
    summary += ("\n\nReconstruction head: 10 coefficients -> Pope tensor "
                "basis (10,6), Frobenius-normalized, 0 extra parameters. "
                "tau = 2*k_RANS*(sum_n g_n T_n + I/3).")
    print("\n" + summary + "\n")
    (C.TAB / "model_summary.txt").write_text(summary)

    weights = list(C.TRAIN.component_weights)
    weights[4] = args.w23
    loss = CompositeLoss(b["scaler_y"].mean_, b["scaler_y"].scale_,
                         b["norms"], get_device(),
                         lambda_phys=args.lambda_phys,
                         lambda_real=args.lambda_real,
                         component_weights=tuple(weights))

    tr, va = make_ptb_loaders(b["X_tr"], B_tr, k_tr, b["y_tr_s"],
                              b["X_va"], B_va, k_va, b["y_va_s"])
    model, hist = train_ptb(model, loss, tr, va,
                            b["scaler_y"].mean_, b["scaler_y"].scale_,
                            epochs=args.epochs, tag=args.tag,
                            ckpt_path=C.CKPT / f"{args.tag}_best.pt")

    y_pred = predict_ptb(model, b["X_te"], B_te, k_te)
    tab = r2_table(b["y_te_raw"], {"RANS": b["rans_te"], "PINN": y_pred})
    print("\nTest R^2:\n", tab.round(4), sep="")
    save_table(tab, f"{args.tag}_vs_rans_r2",
               caption="Component-wise $R^2$ on held-out test cases.")

    save_history(hist, args.tag)
    save_preds(args.tag,
               y_true=b["y_te_raw"], y_pred=y_pred, rans=b["rans_te"],
               X_test=b["X_te"].astype("float32"),
               basis_test=B_te.astype("float32"), k_test=k_te.astype("float32"),
               y_scaler_mean=b["scaler_y"].mean_,
               y_scaler_scale=b["scaler_y"].scale_,
               feature_names=b["feature_names"], **b["meta"])

    hp = dataclasses.asdict(C.TRAIN)
    hp.update(epochs_used=args.epochs or C.TRAIN.epochs,
              split=args.split, tau23_weight=args.w23,
              n_features=b["X_tr"].shape[1],
              features=b["feature_names"],
              architecture="PhysicsTBNN (tensor-basis reconstruction head; "
                            "see paper/architecture_fix_note.md)",
              train_seconds=hist["train_seconds"],
              phys_loss_normalizers=b["norms"],
              tuning_procedure=(
                  "Coarse grid search on the validation split: "
                  "lr in {1e-2,1e-3,1e-4}, batch in {256,512,1024}, "
                  "lambda_phys in {0.05,0.1,0.5}, lambda_real in "
                  "{0.01,0.05,0.1}; the configuration minimizing "
                  "validation total loss was selected "
                  "(see scripts/tune_grid.py)."))
    (C.TAB / "hyperparameters.json").write_text(json.dumps(hp, indent=2))
    print(f"\nDone. Artifacts under outputs/. Training took "
          f"{hist['train_seconds']:.1f}s.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--split", default="random",
                    choices=["random", "explicit", "ood"])
    ap.add_argument("--ood-prefix", default=None)
    ap.add_argument("--tag", default="pinn")
    ap.add_argument("--w23", type=float, default=1.0)
    ap.add_argument("--lambda-phys", type=float, default=None)
    ap.add_argument("--lambda-real", type=float, default=None)
    run(ap.parse_args())
