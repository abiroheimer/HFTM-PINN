"""Task 6 -- Classical ML baselines: Random Forest and XGBoost.

Both are trained on the SAME 8 invariant features and the SAME case split
as the PINN. The Random Forest doubles as the Wu et al. (2018)-style
'physics-informed input features + classical regressor' comparison the
faculty asked for. Trees do not scale to ~540k rows on a laptop, so
training is subsampled to TREE_TRAIN_CAP rows (test set untouched).

Saves outputs/artifacts/trees.npz (rf_pred, xgb_pred, timings) and
outputs/tables/all_models_r2.{csv,md,tex}.
"""
import argparse
import time

import numpy as np

from _common import prepare
import config as C
from src.hftm.evaluate import r2_table, save_table
from src.hftm.train import load_preds, save_preds


def _fit_time(model, X, y):
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


def _infer_us(model, X, reps=1):
    t0 = time.perf_counter()
    for _ in range(reps):
        p = model.predict(X)
    return p, (time.perf_counter() - t0) / reps / len(X) * 1e6


def run(args):
    b = prepare(feature_set="invariant", quick=args.quick)
    rng = np.random.default_rng(C.TRAIN.seed)
    cap = args.cap or C.TREE_TRAIN_CAP
    n = len(b["X_tr"])
    idx = rng.choice(n, size=min(cap, n), replace=False)
    Xt, yt = b["X_tr"][idx], b["y_tr_raw"][idx]
    print(f"Training trees on {len(idx):,}/{n:,} rows "
          f"(cap={cap:,}; test set untouched)")

    from sklearn.ensemble import RandomForestRegressor
    rf_params = dict(C.RF_PARAMS)
    if args.quick:
        rf_params.update(n_estimators=25, max_depth=12)
    rf, rf_t = _fit_time(RandomForestRegressor(**rf_params), Xt, yt)
    rf_pred, rf_us = _infer_us(rf, b["X_te"])
    print(f"RF   trained in {rf_t:,.1f}s | inference {rf_us:.1f} us/sample")

    import xgboost as xgb
    xgb_params = dict(C.XGB_PARAMS)
    if args.quick:
        xgb_params.update(n_estimators=60)
    xg, xg_t = _fit_time(xgb.XGBRegressor(**xgb_params), Xt, yt)
    xg_pred, xg_us = _infer_us(xg, b["X_te"])
    print(f"XGB  trained in {xg_t:,.1f}s | inference {xg_us:.1f} us/sample")

    save_preds("trees", rf_pred=rf_pred.astype("float32"),
               xgb_pred=xg_pred.astype("float32"),
               rf_train_seconds=rf_t, xgb_train_seconds=xg_t,
               rf_infer_us=rf_us, xgb_infer_us=xg_us,
               n_train_used=len(idx))

    preds = {"RANS": b["rans_te"],
             "RF (Wu-2018-style)": rf_pred, "XGBoost": xg_pred}
    for tag, label in (("tbnn", "TBNN"), ("pinn", "PINN")):
        try:
            preds[label] = load_preds(tag)["y_pred"]
        except FileNotFoundError:
            print(f"({tag} artifact missing -- run its script for the full "
                  "table)")
    table = r2_table(b["y_te_raw"], preds)
    print("\nAll models, test R^2:\n", table.round(4), sep="")
    save_table(table, "all_models_r2",
               caption="Component-wise $R^2$ of all models on identical "
                       "held-out test cases. RF/XGB trained on the same "
                       "invariant features.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cap", type=int, default=None)
    run(ap.parse_args())
