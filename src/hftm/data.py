"""Data loading, case metadata, and case-level train/val/test splits."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd

import config as C


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_merged(komega_path=None, ref_path=None, verbose=True) -> pd.DataFrame:
    """Load komega.csv + REF.csv and merge column-wise (row-aligned, as in
    the original notebook). Drops rows with NaN in features/targets."""
    komega_path = komega_path or C.KOMEGA_CSV
    ref_path = ref_path or C.REF_CSV
    df_k = pd.read_csv(komega_path)
    df_r = pd.read_csv(ref_path)
    if len(df_k) != len(df_r):
        raise ValueError(
            f"Row mismatch: komega has {len(df_k)} rows, REF has {len(df_r)}. "
            "The two CSVs must be row-aligned (same dataset version)."
        )
    drop = [c for c in [C.CASE_COL] if c in df_r.columns]
    df = pd.concat([df_k.reset_index(drop=True),
                    df_r.drop(columns=drop).reset_index(drop=True)], axis=1)

    needed = C.RAW_FEATURES + C.TARGET_COLS + [C.CASE_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(
            "Missing expected columns: "
            f"{missing}\nAvailable columns:\n{sorted(df.columns.tolist())}"
        )
    n0 = len(df)
    df = df.dropna(subset=C.RAW_FEATURES + C.TARGET_COLS).reset_index(drop=True)
    if verbose:
        print(f"Loaded {n0:,} rows -> {len(df):,} clean rows "
              f"across {df[C.CASE_COL].nunique()} cases.")
    return df


def find_coord_cols(df: pd.DataFrame):
    """Return (x_col, y_col) if spatial coordinates exist, else None."""
    for cx, cy in C.COORD_CANDIDATES:
        if cx in df.columns and cy in df.columns:
            return cx, cy
    return None


# ---------------------------------------------------------------------------
# Case metadata: flow type + Reynolds number parsed from case names
# ---------------------------------------------------------------------------
_BUMP_NAME = re.compile(r"^H\d+$")  # real bump cases are named h20 ... h42


def flow_type(case: str) -> str:
    up = str(case).upper()
    if _BUMP_NAME.match(up):
        return "Parametric bump"
    for pref, name in C.FLOW_PREFIXES.items():
        if pref in up:
            return name
    return "Other/unknown"


def flow_prefix(case: str) -> str:
    up = str(case).upper()
    if _BUMP_NAME.match(up):
        return "BUMP"
    for pref in C.FLOW_PREFIXES:
        if pref in up:
            return pref
    return "OTHER"


_RE_NUM = re.compile(r"(\d+(?:[p\.]\d+)?)")


def parse_reynolds(case: str):
    """Best-effort Reynolds number from the case name.

    McConkey naming conventions:
      DUCT_1100 / DUCT_3500       -> bulk Re_H (Re = number)
      CNDV_12600, CBFS_13700      -> Re (number)
      BUMP_h20 ... BUMP_h42       -> all at Re ~= 2500 (bump height varies)
      PHLL_case_1p2               -> geometry parameter alpha; Re ~= 5600
    Returns np.nan when it cannot be inferred -- edit the table CSV by hand
    for those rows before putting it in the paper.
    """
    up = str(case).upper()
    m = _RE_NUM.search(up.split("_")[-1])
    if "PHLL" in up or up.startswith("CASE_"):
        return 5600.0            # periodic hills: Re_H = 5600, alpha varies
    if "BUMP" in up or _BUMP_NAME.match(up):
        return 2500.0            # parametric bump: Re ~= 2500, height varies
    if m:
        val = m.group(1).replace("p", ".")
        try:
            v = float(val)
            return v if v > 50 else np.nan  # geometry params like 1p2 -> nan
        except ValueError:
            return np.nan
    return np.nan


def case_table(df: pd.DataFrame, splits: dict[str, list[str]] | None = None
               ) -> pd.DataFrame:
    """One row per case: flow type, parsed Re, #points, split assignment."""
    g = df.groupby(C.CASE_COL, sort=True).size().rename("n_points").reset_index()
    g["flow_type"] = g[C.CASE_COL].map(flow_type)
    g["Re_parsed"] = g[C.CASE_COL].map(parse_reynolds)
    if splits:
        assign = {}
        for name, cases in splits.items():
            for c in cases:
                assign[c] = name
        g["split"] = g[C.CASE_COL].map(assign).fillna("?")
    return g.sort_values(["flow_type", C.CASE_COL]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def split_cases(df: pd.DataFrame, mode: str = "random",
                ood_prefix: str | None = None,
                seed: int | None = None) -> dict[str, list[str]]:
    """Return {'train': [...], 'val': [...], 'test': [...]} case lists.

    mode='random'  : reproduces the notebook (np seed shuffle, 60/20/20).
    mode='explicit': uses EXPLICIT_* lists from config.py.
    mode='ood'     : holds out one whole flow geometry (structurally
                     different) as the test set; val = 20% of remaining
                     cases (random, seeded). This is the faculty-requested
                     out-of-distribution generalization test.
    """
    seed = C.SPLIT_SEED if seed is None else seed
    # plain object ndarray in order of first appearance: shuffles exactly
    # like the notebook's np.random.shuffle(df['Case'].unique()) and avoids
    # pandas-3 StringArray shuffle warnings
    cases = np.array(list(df[C.CASE_COL].unique()), dtype=object)

    if mode == "explicit":
        tr, va, te = (C.EXPLICIT_TRAIN_CASES, C.EXPLICIT_VAL_CASES,
                      C.EXPLICIT_TEST_CASES)
        if not (tr and va and te):
            raise ValueError("EXPLICIT_*_CASES not filled in config.py")
        return {"train": list(tr), "val": list(va), "test": list(te)}

    if mode == "ood":
        pref = (ood_prefix or C.OOD_HOLDOUT_PREFIX).upper()
        test = [c for c in cases if flow_prefix(c) == pref]
        rest = np.array([c for c in cases if flow_prefix(c) != pref])
        if len(test) == 0:
            raise ValueError(f"No cases match OOD prefix '{pref}'. "
                             f"Prefixes present: "
                             f"{sorted({flow_prefix(c) for c in cases})}")
        rng = np.random.default_rng(seed)
        rng.shuffle(rest)
        n_val = max(1, int(round(0.2 * len(rest))))
        return {"train": list(rest[n_val:]), "val": list(rest[:n_val]),
                "test": list(test)}

    # default: notebook-style random case split
    rng_state = np.random.RandomState(seed)  # matches np.random.seed(42)+shuffle
    shuffled = cases.copy()
    rng_state.shuffle(shuffled)
    n = len(shuffled)
    f_tr, f_va, _ = C.SPLIT_FRACS
    i1, i2 = int(f_tr * n), int((f_tr + f_va) * n)
    return {"train": list(shuffled[:i1]), "val": list(shuffled[i1:i2]),
            "test": list(shuffled[i2:])}


def masks_from_splits(df: pd.DataFrame, splits: dict[str, list[str]]):
    # .copy() matters: under pandas copy-on-write, .to_numpy() can return a
    # read-only array, and quick-mode subsampling writes into these masks.
    m = {k: df[C.CASE_COL].isin(v).to_numpy().copy()
         for k, v in splits.items()}
    return m["train"], m["val"], m["test"]