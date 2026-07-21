"""Step 0: check that komega.csv / REF.csv match the expected schema.
Run this FIRST after downloading the data. If anything is missing it tells
you exactly which column names to fix in config.py."""
from _common import ROOT  # noqa: F401  (sys.path bootstrap)

import pandas as pd

import config as C
from src.hftm import data as D


def main():
    print(f"Looking for data in: {C.DATA_DIR}")
    for p in (C.KOMEGA_CSV, C.REF_CSV):
        if not p.exists():
            raise SystemExit(f"MISSING FILE: {p}\n"
                             "Download the dataset first (see README, "
                             "'Getting the data').")
    head_k = pd.read_csv(C.KOMEGA_CSV, nrows=5)
    head_r = pd.read_csv(C.REF_CSV, nrows=5)
    print(f"\nkomega.csv: {head_k.shape[1]} columns")
    print(f"REF.csv:    {head_r.shape[1]} columns")

    need_k = [C.CASE_COL] + C.RAW_FEATURES
    need_r = C.TARGET_COLS
    miss_k = [c for c in need_k if c not in head_k.columns]
    miss_r = [c for c in need_r if c not in head_r.columns]
    if miss_k or miss_r:
        print("\n!! SCHEMA MISMATCH !!")
        if miss_k:
            print(f"komega.csv is missing: {miss_k}")
            print(f"komega.csv actually has: {sorted(head_k.columns)}")
        if miss_r:
            print(f"REF.csv is missing: {miss_r}")
            print(f"REF.csv actually has: {sorted(head_r.columns)}")
        raise SystemExit("Fix the column names in config.py to match, "
                         "then re-run this script.")

    df = D.load_merged()
    coords = D.find_coord_cols(df)
    print(f"\nCoordinate columns for contour plots: "
          f"{coords if coords else 'none found (fig13 will be skipped)'}")
    print(f"Cases ({df[C.CASE_COL].nunique()}): "
          f"{sorted(df[C.CASE_COL].unique().tolist())}")
    print("\nSchema OK. Next: python scripts/01_dataset_table.py")


if __name__ == "__main__":
    main()
