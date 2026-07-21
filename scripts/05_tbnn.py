"""Task 5 -- TBNN baseline (Ling et al., JFM 2016) on the same split.

Predicts b_ij = sum_n g^(n)(lambda_1..5) T^(n); tau = 2 k_RANS (b + I/3).
Saves outputs/artifacts/tbnn.npz and outputs/tables/tbnn_vs_pinn_r2.*
"""
import argparse

import numpy as np

from _common import prepare, ROOT
import config as C
from src.hftm import data as D, features as F
from src.hftm.evaluate import r2_table, save_table
from src.hftm.tbnn import make_tbnn_loaders, predict_tbnn, train_tbnn
from src.hftm.train import load_preds, save_preds


def run(args):
    b = prepare(feature_set="invariant", quick=args.quick)
    df, (m_tr, m_va, m_te) = b["df"], b["masks"]

    print("Building Pope tensor bases (this is vectorized; ~1 min on the "
          "full data)...")
    lam, B = F.pope_bases_and_invariants(df)
    k = np.maximum(df[C.K_COL].to_numpy(), 0.0)
    y = df[C.TARGET_COLS].to_numpy()

    sc = F.fit_scaler(lam[m_tr])
    lam_s = F.transform_clip(sc, lam)

    tr, va = make_tbnn_loaders(lam_s, B, k, y, m_tr, m_va)
    model, hist = train_tbnn(tr, va, epochs=args.epochs)

    yp = predict_tbnn(model, lam_s[m_te], B[m_te], k[m_te])
    from src.hftm.train import save_history
    save_history(hist, "tbnn")
    save_preds("tbnn", y_pred=yp.astype("float32"))

    preds = {"RANS": b["rans_te"], "TBNN": yp}
    try:
        preds["PINN"] = load_preds("pinn")["y_pred"]
    except FileNotFoundError:
        print("(pinn artifact not found yet -- table will show RANS vs "
              "TBNN only; rerun after scripts/03)")
    table = r2_table(b["y_te_raw"], preds)
    print("\n", table.round(4), sep="")
    save_table(table, "tbnn_vs_pinn_r2",
               caption="TBNN (Ling et al. 2016) versus the proposed PINN, "
                       "$R^2$ on held-out test cases.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    run(ap.parse_args())
