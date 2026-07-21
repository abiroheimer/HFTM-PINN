"""Task 2 -- Invariant feature engineering.

Builds the 8-feature matrix, prints what each feature means physically,
and NUMERICALLY verifies rotational invariance: it applies a random 3-D
rotation Q to S and R (S -> Q S Q^T, R -> Q R Q^T), recomputes all
features, and reports the maximum relative change (should be ~1e-12).
That number is a strong sentence for the paper. Saves:
  outputs/tables/feature_summary.csv
  (the invariance paragraph for the paper is paper/invariance_statement.md)
"""
import numpy as np
import pandas as pd

from _common import prepare
import config as C
from src.hftm import data as D, features as F
from src.hftm.evaluate import save_table


def random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def rotate_df(df, Q):
    """Return a copy of df whose S, R (and U) columns are rotated by Q."""
    S = F.assemble_S(df)
    R = F.assemble_R(df)
    S2 = np.einsum("ab,nbc,dc->nad", Q, S, Q)
    R2 = np.einsum("ab,nbc,dc->nad", Q, R, Q)
    out = df.copy()
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    for col, (i, j) in zip(C.S_COLS, pairs):
        out[col] = S2[:, i, j]
    for col, (i, j) in zip(C.R_COLS, [(0, 1), (0, 2), (1, 2)]):
        out[col] = R2[:, i, j]
    U = df[C.U_COLS].to_numpy() @ Q.T
    for c, k in zip(C.U_COLS, range(3)):
        out[c] = U[:, k]
    return out


def main():
    C.ensure_dirs()
    df = D.load_merged()
    sample = df.sample(min(len(df), 50_000), random_state=0)

    X = F.invariant_features(sample)
    print("\nFeature matrix X:", X.shape)
    print("\nPhysical meaning of each input feature:")
    for name in C.INVARIANT_FEATURES:
        print(f"  {name:<13} {F.FEATURE_MEANING[name]}")

    stats = X.describe().T[["mean", "std", "min", "max"]]
    save_table(stats, "feature_summary", float_fmt="%.4g")

    # --- rotational-invariance check -------------------------------------
    # Each invariant is compared at its NATURAL magnitude scale
    # (||S_hat||^p ||R_hat||^q for the matching tensor powers), because
    # I3 = tr(S^3) and I4 = tr(R^2 S) are analytically ~0 in 2-D-mean
    # flows through cancellation of large terms; normalizing by their own
    # (near-zero) values would only measure floating-point noise.
    Q = random_rotation(seed=1)
    Xr = F.invariant_features(rotate_df(sample, Q))
    Sh, Rh = F.normalized_tensors(sample)
    nS = np.linalg.norm(Sh, axis=(1, 2))
    nR = np.linalg.norm(Rh, axis=(1, 2))
    natural = {
        "I1_trS2": nS ** 2, "I2_trR2": nR ** 2, "I3_trS3": nS ** 3,
        "I4_trR2S": nR ** 2 * nS, "I5_trR2S2": nR ** 2 * nS ** 2,
    }
    scale = np.array([max(natural[f].max(), 1e-12) if f in natural
                      else max(np.abs(X[f]).max(), 1e-12)
                      for f in C.INVARIANT_FEATURES])
    rel = np.abs(Xr.to_numpy() - X.to_numpy()) / scale
    per_feat = pd.Series(rel.max(axis=0), index=C.INVARIANT_FEATURES,
                         name="max_change_over_natural_scale")
    worst = float(per_feat.max())
    print("\nRotational invariance check (random rotation Q), error "
          "normalized by each invariant's natural scale:")
    print(per_feat.map("{:.3e}".format).to_string())
    verdict = ("machine precision -- exactly invariant"
               if worst < 1e-9 else "NOT invariant -- investigate!")
    print(f"  worst case {worst:.3e} -> {verdict}. Quote this in the "
          "paper (Sec. Methodology).")
    per_feat.to_csv(C.TAB / "invariance_check.csv")
    print("\nInvariance paragraph for the paper: "
          "paper/invariance_statement.md")


if __name__ == "__main__":
    main()
