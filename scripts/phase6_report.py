"""Phase 6 aggregation: multi-case master table (RANS vs ML one-shot) with
overall L2(U/Ub) vs DNS and bottom-wall reattachment length x_r for RANS, ML,
and DNS. Uses the shared aposteriori_lib machinery (R4).

Expects, per case, in openfoam_out/p6/:
    C_<case>       cell centres (writeCellCentres)
    U_rans_<case>  converged kOmega baseline U
    U_ml_<case>    frozen ML one-shot U
    dns_<case>.dat DNS (x y U ...)   (.dat native or converted from .vtr)

Usage:
    python scripts/phase6_report.py --cases case_0p5 case_0p8 case_1p0 ...
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import aposteriori_lib as A  # noqa: E402

P6 = Path("openfoam_out/p6")
UB = 0.020188


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+",
                    default=["case_0p5", "case_0p8", "case_1p0",
                             "case_1p2", "case_1p5"])
    ap.add_argument("--out", default=str(P6 / "master_table.csv"))
    args = ap.parse_args()

    rows = []
    print(f"{'case':10s} {'L2_RANS':>9s} {'L2_ML':>9s} {'dL2%':>7s}  "
          f"{'xr_DNS':>7s} {'xr_RANS':>8s} {'xr_ML':>7s}")
    for case in args.cases:
        C = P6 / f"C_{case}"
        Ur = P6 / f"U_rans_{case}"
        Um = P6 / f"U_ml_{case}"
        dns = P6 / f"dns_{case}.dat"
        if not all(p.exists() for p in (C, Ur, Um, dns)):
            print(f"{case:10s}  SKIP (missing files: "
                  f"{[p.name for p in (C,Ur,Um,dns) if not p.exists()]})")
            rows.append((case, None, None, None, None, None, None))
            continue
        l2r = A.evaluate_field(C, Ur, dns, UB)["overall"]
        l2m = A.evaluate_field(C, Um, dns, UB)["overall"]
        xr_dns = A.reattachment_from_dns(dns)
        xr_r = A.reattachment_length(C, Ur)
        xr_m = A.reattachment_length(C, Um)
        dpct = 100 * (l2r - l2m) / l2r
        rows.append((case, l2r, l2m, dpct, xr_dns, xr_r, xr_m))

        def f(v):
            return f"{v:7.3f}" if v is not None else "   n/a "
        print(f"{case:10s} {l2r:9.4f} {l2m:9.4f} {dpct:6.1f}%  "
              f"{f(xr_dns)} {f(xr_r):>8s} {f(xr_m)}")

    with open(args.out, "w") as fo:
        fo.write("case,L2_RANS,L2_ML,dL2_pct,xr_DNS,xr_RANS,xr_ML\n")
        for (c, a, b, d, xd, xr, xm) in rows:
            def g(v):
                return f"{v:.5f}" if v is not None else ""
            fo.write(f"{c},{g(a)},{g(b)},{g(d)},{g(xd)},{g(xr)},{g(xm)}\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
