"""Phase 2.5 cross-check: does our live kOmega solve match the training dataset?

The network was trained on the McConkey komega.csv fields. Our modernized
OpenFOAM v2312 kOmega solve should reproduce those fields closely (not exactly:
different OF version, BC details, wall functions). This script quantifies the
agreement on U_x and k for case_1p0, cell-for-cell (mesh order is identical, as
verified by the export_tauml centre check).

Usage:
    python scripts/crosscheck_komega.py \
        --u  <path to converged U>  --k <path to converged k> \
        --case case_1p0

Reports R^2 and relative L2 for U_x and k. Gate: R^2(U_x) >= 0.9 to proceed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C  # noqa: E402
from src.hftm import data as D  # noqa: E402
import aposteriori_lib as A  # noqa: E402


def r2(pred, ref):
    ss_res = np.sum((pred - ref) ** 2)
    ss_tot = np.sum((ref - ref.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--u", required=True, help="converged OpenFOAM U field")
    ap.add_argument("--k", required=True, help="converged OpenFOAM k field")
    ap.add_argument("--case", default="case_1p0")
    ap.add_argument("--ncells", type=int, default=14751)
    args = ap.parse_args()

    df_all = D.load_merged(verbose=False)
    df = df_all[df_all[C.CASE_COL] == args.case].reset_index(drop=True)
    if len(df) != args.ncells:
        raise SystemExit(f"case rows {len(df)} != ncells {args.ncells}")

    Ux_solve = A.read_foam_vector(args.u)[:, 0]
    k_solve = A.read_foam_scalar(args.k)
    if len(k_solve) == 1:
        k_solve = np.full(args.ncells, k_solve[0])

    Ux_ref = df["komega_U_1"].to_numpy()
    k_ref = df[C.K_COL].to_numpy()

    print(f"case {args.case}, {args.ncells} cells")
    print(f"  U_x  solve range [{Ux_solve.min():.4f},{Ux_solve.max():.4f}]  "
          f"dataset [{Ux_ref.min():.4f},{Ux_ref.max():.4f}]")
    print(f"  U_x  R^2 = {r2(Ux_solve, Ux_ref):.4f}   "
          f"relL2 = {rel_l2(Ux_solve, Ux_ref):.4f}")
    print(f"  k    R^2 = {r2(k_solve, k_ref):.4f}   "
          f"relL2 = {rel_l2(k_solve, k_ref):.4f}")

    ok = r2(Ux_solve, Ux_ref) >= 0.9
    print(f"\nGATE R^2(U_x) >= 0.9: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
