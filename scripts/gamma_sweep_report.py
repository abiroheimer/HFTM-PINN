"""Phase 3 aggregation: stress-blending (gamma) sweep table + plot.

Evaluates overall and per-station L2(U/Ub) vs DNS for a set of blended-injection
velocity fields, where the injected term is gamma * dev(tauML). gamma=0 is the
RANS baseline (no injection). Uses the shared aposteriori_lib machinery (R4).

Usage:
    python scripts/gamma_sweep_report.py --C <C> --dns <dns> --ub 0.020188 \
        --rans <U_rans> --field 0.25=<U> --field 0.5=<U> ... \
        --out openfoam_out/p2/gamma_sweep

Writes <out>_table.csv and <out>_plot.png; prints the argmin gamma.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import aposteriori_lib as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", required=True)
    ap.add_argument("--dns", required=True)
    ap.add_argument("--ub", type=float, required=True)
    ap.add_argument("--rans", required=True, help="gamma=0 baseline U field")
    ap.add_argument("--field", action="append", default=[],
                    help="gamma=path pairs, e.g. 0.5=openfoam_out/p2/U_g0.5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    entries = [(0.0, args.rans)]
    for spec in args.field:
        g, p = spec.split("=", 1)
        entries.append((float(g), p))
    entries.sort(key=lambda t: t[0])

    stations = A.STATIONS
    rows = []
    for g, path in entries:
        r = A.evaluate_field(args.C, path, args.dns, args.ub, stations)
        rows.append((g, r["overall"], r["l2_by_station"]))

    # table
    csv = Path(f"{args.out}_table.csv")
    with csv.open("w") as f:
        f.write("gamma,overall_L2," + ",".join(f"x{s}" for s in stations) + "\n")
        for g, ov, by in rows:
            per = ",".join(f"{by.get(s, float('nan')):.5f}" for s in stations)
            f.write(f"{g},{ov:.5f},{per}\n")
    print(f"Wrote {csv}")

    gammas = [g for g, _, _ in rows]
    overalls = [ov for _, ov, _ in rows]
    best_i = int(np.argmin(overalls))
    best_g = gammas[best_i]

    # plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(gammas, overalls, "o-", color="#2b6cb0", lw=1.8)
    ax.axhline(overalls[0], color="gray", ls="--", lw=1,
               label=f"RANS (gamma=0) = {overalls[0]:.4f}")
    ax.scatter([best_g], [overalls[best_i]], color="crimson", zorder=5,
               label=f"min at gamma={best_g} ({overalls[best_i]:.4f})")
    ax.set_xlabel(r"blending factor $\gamma$")
    ax.set_ylabel(r"overall $L_2(U/U_b)$ vs DNS")
    ax.set_title("Stress-blending sweep (case_1p0, kOmega)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    png = Path(f"{args.out}_plot.png")
    fig.savefig(png, dpi=160)
    print(f"Wrote {png}")

    print("\ngamma  overall_L2  vs_RANS%")
    for g, ov, _ in rows:
        pct = 100 * (overalls[0] - ov) / overalls[0]
        print(f"{g:5.2f}  {ov:.5f}    {pct:+.1f}")
    print(f"\nargmin overall L2: gamma* = {best_g} (L2 {overalls[best_i]:.5f}, "
          f"{100*(overalls[0]-overalls[best_i])/overalls[0]:+.1f}% vs RANS)")


if __name__ == "__main__":
    main()
