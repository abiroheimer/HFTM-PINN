"""Generic a-posteriori evaluation: compare an ML-corrected run and a RANS
baseline against DNS, using the shared aposteriori_lib machinery (Rule R4).

Usage:
    python scripts/eval_run.py --C <C_centres> --rans <U_rans> --ml <U_ml> \
        --dns <dns_mean.dat> --ub 0.020188 --out openfoam_out/p2_oneshot \
        --title "case_1p0 kOmega one-shot"

Writes <out>_l2.csv and <out>_profiles.png; prints the overall RANS/ML L2.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import aposteriori_lib as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", required=True)
    ap.add_argument("--rans", required=True)
    ap.add_argument("--ml", required=True)
    ap.add_argument("--dns", required=True)
    ap.add_argument("--ub", type=float, required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    s = A.compare(args.C, args.rans, args.ml, args.dns, args.ub,
                  out_prefix=args.out, title=args.title)
    print(f"Wrote {s['csv']}")
    print(f"Wrote {s['png']}")
    print(f"RANS {s['rans']:.4f}  ML {s['ml']:.4f}  reduction {s['pct']:.1f}%")


if __name__ == "__main__":
    main()
