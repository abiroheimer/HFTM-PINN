"""Invariant feature engineering (Task 2) and Pope tensor bases for TBNN.

All 8 model inputs are scalar invariants: they are unchanged by Galilean
transformations (they depend only on velocity *gradients* and turbulence
scalars, never on the velocity itself) and by rotations/reflections of the
coordinate frame (they are traces of powers of S_hat and R_hat, and ratios
of frame-independent scalars). See paper/invariance_statement.md for the
paragraph to paste into the paper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as C

FEATURE_MEANING = {
    "I1_trS2":     "tr(S^2): overall strain-rate intensity (shear magnitude)",
    "I2_trR2":     "tr(R^2): rotation intensity (always <= 0; swirl strength)",
    "I3_trS3":     "tr(S^3): strain-state topology (sign separates axisymmetric "
                   "expansion from contraction)",
    "I4_trR2S":    "tr(R^2 S): lowest-order strain-rotation interaction",
    "I5_trR2S2":   "tr(R^2 S^2): higher-order strain-rotation coupling",
    "q6_PoverEps": "P_k/eps = 2 nu_t S:S / eps: production-to-dissipation ratio "
                   "(local equilibrium indicator)",
    "q7_ReWall":   "sqrt(k) d / nu_t: wall-distance turbulence Reynolds number "
                   "(distinguishes near-wall from outer flow)",
    "q8_dOverLt":  "d eps / k^{3/2}: wall distance over turbulence length scale",
}


# ---------------------------------------------------------------------------
# Tensor assembly
# ---------------------------------------------------------------------------
def assemble_S(df: pd.DataFrame) -> np.ndarray:
    """Symmetric strain-rate tensor S (N,3,3) from the 6 komega_S_* columns."""
    N = len(df)
    S = np.zeros((N, 3, 3))
    s11, s12, s13, s22, s23, s33 = (df[c].to_numpy() for c in C.S_COLS)
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = s11, s22, s33
    S[:, 0, 1] = S[:, 1, 0] = s12
    S[:, 0, 2] = S[:, 2, 0] = s13
    S[:, 1, 2] = S[:, 2, 1] = s23
    return S


def assemble_R(df: pd.DataFrame) -> np.ndarray:
    """Antisymmetric rotation-rate tensor R (N,3,3) from komega_R_* columns."""
    N = len(df)
    R = np.zeros((N, 3, 3))
    r12, r13, r23 = (df[c].to_numpy() for c in C.R_COLS)
    R[:, 0, 1], R[:, 1, 0] = r12, -r12
    R[:, 0, 2], R[:, 2, 0] = r13, -r13
    R[:, 1, 2], R[:, 2, 1] = r23, -r23
    return R


def time_scale(df: pd.DataFrame) -> np.ndarray:
    """Turbulence time scale T_t = k / eps (with a floor on eps)."""
    k = df[C.K_COL].to_numpy()
    eps = np.maximum(df[C.EPS_COL].to_numpy(), C.EPS_FLOOR)
    return k / eps


def normalized_tensors(df: pd.DataFrame):
    """S_hat = T_t * S, R_hat = T_t * R (dimensionless)."""
    Tt = time_scale(df).reshape(-1, 1, 1)
    return Tt * assemble_S(df), Tt * assemble_R(df)


def _tr(A):  # trace over the last two axes
    return np.trace(A, axis1=1, axis2=2)


# ---------------------------------------------------------------------------
# The 8 invariant model inputs (Task 2 / Task 13)
# ---------------------------------------------------------------------------
def invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    Sh, Rh = normalized_tensors(df)
    S2, R2 = Sh @ Sh, Rh @ Rh
    k = df[C.K_COL].to_numpy()
    eps = np.maximum(df[C.EPS_COL].to_numpy(), C.EPS_FLOOR)
    nut = np.maximum(df[C.NUT_COL].to_numpy(), C.EPS_FLOOR)
    d = df[C.WALLDIST_COL].to_numpy()
    S = assemble_S(df)
    SdotS = np.einsum("nij,nij->n", S, S)          # S:S (frame invariant)

    feats = {
        "I1_trS2":     _tr(S2),
        "I2_trR2":     _tr(R2),
        "I3_trS3":     _tr(S2 @ Sh),
        "I4_trR2S":    _tr(R2 @ Sh),
        "I5_trR2S2":   _tr(R2 @ S2),
        "q6_PoverEps": 2.0 * nut * SdotS / eps,
        "q7_ReWall":   np.sqrt(np.maximum(k, 0.0)) * d / nut,
        "q8_dOverLt":  d * eps / np.maximum(k, C.EPS_FLOOR) ** 1.5,
    }
    X = pd.DataFrame(feats, index=df.index)[C.INVARIANT_FEATURES]
    return X.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """The 23 non-invariant RANS features from the original notebook
    (ablation condition A only)."""
    return df[C.RAW_FEATURES].copy()


# ---------------------------------------------------------------------------
# Pope tensor bases + 5 invariants (for the TBNN baseline, Ling et al. 2016)
# ---------------------------------------------------------------------------
_VOIGT = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]


def _voigt6(T):  # (N,3,3) -> (N,6) in [11,12,13,22,23,33] order
    return np.stack([T[:, i, j] for i, j in _VOIGT], axis=1)


def pope_bases_and_invariants(df: pd.DataFrame):
    """Return (lambdas (N,5), bases (N,10,6)) using S_hat, R_hat.

    b = sum_n g^(n)(lambda_1..5) * T^(n); tau = 2k (b + I/3).
    """
    Sh, Rh = normalized_tensors(df)
    I = np.eye(3)[None, :, :]
    S2, R2 = Sh @ Sh, Rh @ Rh
    SR, RS = Sh @ Rh, Rh @ Sh

    lam = np.stack([_tr(S2), _tr(R2), _tr(S2 @ Sh), _tr(R2 @ Sh),
                    _tr(R2 @ S2)], axis=1)

    T = [None] * 10
    T[0] = Sh
    T[1] = SR - RS
    T[2] = S2 - (_tr(S2) / 3.0)[:, None, None] * I
    T[3] = R2 - (_tr(R2) / 3.0)[:, None, None] * I
    T[4] = Rh @ S2 - S2 @ Rh
    T[5] = R2 @ Sh + Sh @ R2 - (2.0 / 3.0) * _tr(Sh @ R2)[:, None, None] * I
    T[6] = (Rh @ Sh) @ R2 - R2 @ (Sh @ Rh)
    T[7] = (Sh @ Rh) @ S2 - S2 @ (Rh @ Sh)
    T[8] = R2 @ S2 + S2 @ R2 - (2.0 / 3.0) * _tr(S2 @ R2)[:, None, None] * I
    T[9] = (Rh @ S2) @ R2 - (R2 @ S2) @ Rh

    B = np.stack([_voigt6(t) for t in T], axis=1)  # (N,10,6)
    lam = np.nan_to_num(lam, nan=0.0, posinf=0.0, neginf=0.0)
    B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)
    # Normalize each basis to unit Frobenius norm per sample. Raw bases
    # span ~5 orders of magnitude (T10 contains 5th tensor powers), which
    # makes the g_n(lambda) regression hopelessly ill-conditioned and the
    # reconstructed tau explode. Unit-norm bases keep |b| <= sum|g_n|.
    # State this conditioning fix in the paper's TBNN description.
    fro = np.sqrt((B ** 2).sum(axis=2, keepdims=True))
    dup = np.array([1.0, 2.0, 2.0, 1.0, 2.0, 1.0])  # off-diag counted twice
    fro = np.sqrt((B ** 2 * dup[None, None, :]).sum(axis=2, keepdims=True))
    B = B / np.maximum(fro, 1e-12)
    return lam, B


# ---------------------------------------------------------------------------
# Scaling helpers (fit on TRAIN only; clip standardized features)
# ---------------------------------------------------------------------------
def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    return StandardScaler().fit(X_train)


def transform_clip(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    Z = scaler.transform(X)
    c = C.FEATURE_CLIP_SIGMA
    return np.clip(Z, -c, c)
