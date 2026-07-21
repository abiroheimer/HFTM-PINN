"""Convert a periodic-hills DNS mean.vtr (VTK RectilinearGrid, ASCII) to the
same 3-column (x  y  U) text format the .dat DNS files use, so the shared
aposteriori_lib.read_dns can consume it. Only case_0p5 and case_1p5 ship .vtr;
0p8/1p0/1p2 already have mean_files.dat.

The grid is nx*ny points with X varying fastest (VTK convention), fields UMEAN,
VMEAN, WMEAN, PMEAN stored as flat scalar DataArrays. U is already normalized by
bulk velocity (range ~[-0.3, 1.2]), matching the .dat convention.

Usage:
    python scripts/vtr_to_dat.py --vtr mean.vtr --out dns_0p5.dat
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

import numpy as np


def _array_after(txt, name):
    """Extract the whitespace-separated float list of the DataArray named `name`."""
    m = re.search(rf'Name="{name}"[^>]*>(.*?)</DataArray>', txt, re.S)
    if not m:
        raise SystemExit(f"DataArray {name} not found")
    return np.array([float(v) for v in m.group(1).split()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vtr", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    txt = Path(args.vtr).read_text()
    X = _array_after(txt, "X_COORDINATES")
    Y = _array_after(txt, "Y_COORDINATES")
    U = _array_after(txt, "UMEAN")
    nx, ny = len(X), len(Y)
    if len(U) != nx * ny:
        raise SystemExit(f"UMEAN len {len(U)} != nx*ny {nx*ny}")

    # VTK RectilinearGrid point order: X fastest, then Y. point = i + j*nx.
    xg = np.tile(X, ny)
    yg = np.repeat(Y, nx)
    out = np.column_stack([xg, yg, U])
    np.savetxt(args.out, out, fmt="%.8e")
    print(f"Wrote {args.out}: {len(out)} points, "
          f"x[{X.min():.2f},{X.max():.2f}] y[{Y.min():.2f},{Y.max():.2f}] "
          f"U[{U.min():.3f},{U.max():.3f}]")


if __name__ == "__main__":
    main()
