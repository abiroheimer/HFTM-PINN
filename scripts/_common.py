"""Shared bootstrap for all scripts: run any script from anywhere via
`python scripts/03_train_pinn.py ...`; no package installation needed."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import config as C  # noqa: E402
from src.hftm import data as D, features as F  # noqa: E402


def prepare(feature_set: str = "invariant", split: str = "random",
            ood_prefix: str | None = None, quick: bool = False,
            quick_cap: tuple = (40_000, 15_000, 15_000), seed: int = 42,
            verbose: bool = True) -> dict:
    """Load data, split by case, build features, standardize (train-fit).

    Returns a dict with everything the experiments need. `quick=True`
    subsamples rows inside each split (cases untouched) -- smoke tests only,
    never for paper numbers.
    """
    C.ensure_dirs()
    df = D.load_merged(verbose=verbose)
    splits = D.split_cases(df, mode=split, ood_prefix=ood_prefix)
    m_tr, m_va, m_te = D.masks_from_splits(df, splits)

    if quick:
        rng = np.random.default_rng(seed)
        for m, cap in zip((m_tr, m_va, m_te), quick_cap):
            idx = np.flatnonzero(m)
            if len(idx) > cap:
                drop = rng.choice(idx, size=len(idx) - cap, replace=False)
                m[drop] = False
        if verbose:
            print(f"[quick] subsampled to train={m_tr.sum():,} "
                  f"val={m_va.sum():,} test={m_te.sum():,}")

    if feature_set == "invariant":
        Xdf = F.invariant_features(df)
        feature_names = list(C.INVARIANT_FEATURES)
    elif feature_set == "raw":
        Xdf = F.raw_features(df)
        feature_names = list(C.RAW_FEATURES)
    else:
        raise ValueError(feature_set)

    X = Xdf.to_numpy(dtype=np.float64)
    y = df[C.TARGET_COLS].to_numpy(dtype=np.float64)
    rans = df[C.RANS_TAU_COLS].to_numpy(dtype=np.float64)

    from src.hftm.features import fit_scaler, transform_clip
    sx = fit_scaler(X[m_tr])
    sy = fit_scaler(y[m_tr])
    Xs = {k: transform_clip(sx, X[m]) for k, m in
          zip(("tr", "va", "te"), (m_tr, m_va, m_te))}
    ys = {k: sy.transform(y[m]) for k, m in
          zip(("tr", "va", "te"), (m_tr, m_va, m_te))}

    from src.hftm.losses import physics_normalizers
    norms = physics_normalizers(y[m_tr])

    coords = D.find_coord_cols(df)
    meta = {
        "cases": df.loc[m_te, C.CASE_COL].to_numpy().astype(str),
        "wallDistance": df.loc[m_te, C.WALLDIST_COL].to_numpy(),
        "U1": df.loc[m_te, C.U_COLS[0]].to_numpy(),
        "cx": df.loc[m_te, coords[0]].to_numpy() if coords else np.array([]),
        "cy": df.loc[m_te, coords[1]].to_numpy() if coords else np.array([]),
    }

    if verbose:
        print(f"Split ({split}): train={m_tr.sum():,} rows "
              f"({len(splits['train'])} cases) | val={m_va.sum():,} "
              f"({len(splits['val'])}) | test={m_te.sum():,} "
              f"({len(splits['test'])})")
        print(f"Features: {feature_set} ({len(feature_names)})")

    return dict(df=df, splits=splits, masks=(m_tr, m_va, m_te),
                X_tr=Xs["tr"], X_va=Xs["va"], X_te=Xs["te"],
                y_tr_s=ys["tr"], y_va_s=ys["va"], y_te_s=ys["te"],
                y_tr_raw=y[m_tr], y_te_raw=y[m_te],
                rans_te=rans[m_te], rans_tr=rans[m_tr],
                scaler_X=sx, scaler_y=sy, norms=norms,
                feature_names=feature_names, meta=meta,
                k_rans_all=df[C.K_COL].to_numpy())
