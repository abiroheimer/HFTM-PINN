"""A-posteriori comparison for periodic-hills (case_1p0) frozen-stress test.

Thin wrapper around scripts/aposteriori_lib.py (the single source of truth for
field parsing, DNS interpolation, and per-station L2). Reproduces the original
anchor result: RANS 0.2927, ML 0.3004 (-2.6%).

Reads on the SAME 14,751-cell mesh:
  - openfoam_out/U_rans    baseline RANS (converged)
  - openfoam_out/U_ml      frozen ML-stress corrected
  - openfoam_out/C_centres cell centres (x y z), same order as both U files
  - openfoam_out/dns_mean.dat  DNS reference (columns x y U V ...)

Writes:
  - openfoam_out/aposteriori_profiles.png
  - openfoam_out/aposteriori_l2.csv

Run on Windows: python compare_aposteriori.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
import aposteriori_lib as A  # noqa: E402

OUT = Path("openfoam_out")
UB_CFD = 0.020188  # meanVelocityForce Ubar for case_1p0


def main():
    summary = A.compare(
        OUT / "C_centres", OUT / "U_rans", OUT / "U_ml", OUT / "dns_mean.dat",
        UB_CFD, out_prefix=str(OUT / "aposteriori"),
        title="Periodic hills (case_1p0): a-posteriori streamwise velocity")
    print(f"Wrote {summary['png']}")
    print(f"Wrote {summary['csv']}")
    print("\nOverall streamwise-velocity L2 error vs DNS:")
    print(f"  RANS baseline : {summary['rans']:.4f}")
    print(f"  ML-corrected  : {summary['ml']:.4f}")
    print(f"  reduction     : {summary['pct']:.1f}%")


if __name__ == "__main__":
    main()
