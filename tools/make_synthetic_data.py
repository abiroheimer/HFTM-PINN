"""Generate a small synthetic dataset with EXACTLY the same schema as the
real McConkey komega.csv / REF.csv, so the whole pipeline can be smoke-
tested end-to-end before downloading 1.6 GB. Physics is plausible but
fake -- never use these numbers in the paper.

Usage:  python tools/make_synthetic_data.py          # writes to ./data
        python tools/make_synthetic_data.py --out somewhere/else
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

CASES = [  # (name, geometry parameter theta, n points)
    ("PHLL_case_0p5", 0.5, 3000), ("PHLL_case_0p8", 0.8, 3000),
    ("PHLL_case_1p0", 1.0, 3000), ("PHLL_case_1p2", 1.2, 3000),
    ("DUCT_1100", 1.1, 2500), ("DUCT_1300", 1.3, 2500),
    ("DUCT_2000", 2.0, 2500),
    ("BUMP_h20", 2.0, 2500), ("BUMP_h31", 3.1, 2500),
    ("CNDV_12600", 1.26, 2500),
]


def make_case(name, theta, n, rng):
    x = rng.uniform(0, 9, n)
    d = rng.uniform(1e-3, 1.0, n)              # wall distance in (0,1]
    y = d.copy()

    U1 = (1 / 0.41) * np.log(1 + 120 * d) * (1 + 0.15 * theta
                                             * np.sin(0.7 * x))
    U2 = 0.08 * theta * np.sin(0.7 * x) * (1 - d)
    U3 = np.zeros(n)

    k = 0.05 * theta * (d ** 0.5) * np.exp(-2.0 * d) \
        * (1 + 0.3 * np.sin(0.5 * x)) + 1e-4
    eps = k ** 1.5 / (0.2 * d + 0.02)
    omega = eps / (0.09 * k)
    nut = 0.09 * k / omega                      # = k/omega * Cmu

    dUdy = (120 / 0.41) / (1 + 120 * d) * (1 + 0.15 * theta
                                           * np.sin(0.7 * x))
    dVdx = 0.056 * theta * np.cos(0.7 * x) * (1 - d)
    S11 = 0.15 * theta * U1 * 0.7 * np.cos(0.7 * x) / \
        np.maximum(1 + 0.15 * theta * np.sin(0.7 * x), 0.5) * 0.05
    S12 = 0.5 * (dUdy + dVdx)
    S22 = -S11                                  # ~incompressible in-plane
    S13 = 0.02 * theta * np.sin(1.3 * x) * d    # weak 3-D strain
    S23 = 0.01 * theta * np.cos(1.1 * x) * d    # tiny -> tau_23 near zero
    S33 = np.zeros(n)
    R12 = 0.5 * (dUdy - dVdx)
    R13 = 0.3 * S13
    R23 = 0.3 * S23

    # RANS (Boussinesq) stresses from the k-omega fields
    def boussinesq(kk, nn):
        t = {}
        for comp, S in zip(("11", "12", "13", "22", "23", "33"),
                           (S11, S12, S13, S22, S23, S33)):
            iso = (2.0 / 3.0) * kk if comp in ("11", "22", "33") else 0.0
            t[comp] = iso - 2.0 * nn * S
        return t

    rans = boussinesq(k, nut)

    # 'DNS' truth: different k & nut + anisotropy tied to invariants,
    # so there is real structure for the models to learn.
    k_dns = k * (1.15 + 0.25 * np.tanh(3 * (d - 0.3))
                 + 0.1 * np.sin(0.9 * x))
    nut_dns = nut * (0.8 + 0.3 * np.exp(-5 * d))
    tdns = boussinesq(k_dns, nut_dns)
    aniso = 0.12 * k_dns * np.tanh(S12 * k / np.maximum(eps, 1e-8))
    tdns["11"] = tdns["11"] + aniso
    tdns["22"] = tdns["22"] - 0.6 * aniso
    tdns["33"] = tdns["33"] - 0.4 * aniso
    noise = lambda s: rng.normal(0, s, n)  # noqa: E731
    scale = np.median(k_dns)
    for comp in tdns:
        tdns[comp] = tdns[comp] + noise(0.01 * scale)
    # keep the truth realizable: floor diagonals at ~0
    for comp in ("11", "22", "33"):
        tdns[comp] = np.maximum(tdns[comp], 1e-8)

    ko = pd.DataFrame({
        C.CASE_COL: name, "komega_C_1": x, "komega_C_2": y,
        C.K_COL: k, C.EPS_COL: eps, C.OMEGA_COL: omega, C.NUT_COL: nut,
        C.WALLDIST_COL: d,
        "komega_U_1": U1, "komega_U_2": U2, "komega_U_3": U3,
        "komega_S_11": S11, "komega_S_12": S12, "komega_S_13": S13,
        "komega_S_22": S22, "komega_S_23": S23, "komega_S_33": S33,
        "komega_R_12": R12, "komega_R_13": R13, "komega_R_23": R23,
        **{f"komega_turbR_{c}": rans[c] for c in
           ("11", "12", "13", "22", "23", "33")},
    })
    ref = pd.DataFrame({
        C.CASE_COL: name,
        **{f"REF_tau_{c}": tdns[c] for c in
           ("11", "12", "13", "22", "23", "33")},
    })
    return ko, ref


def main(out):
    rng = np.random.default_rng(7)
    kos, refs = zip(*(make_case(nm, th, n, rng) for nm, th, n in CASES))
    ko, ref = pd.concat(kos, ignore_index=True), pd.concat(refs,
                                                           ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    ko.to_csv(out / "komega.csv", index=False)
    ref.to_csv(out / "REF.csv", index=False)
    print(f"Wrote {out/'komega.csv'} {ko.shape} and {out/'REF.csv'} "
          f"{ref.shape}  ({len(CASES)} cases)")
    print("SYNTHETIC data -- pipeline testing only, never paper numbers.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=C.DATA_DIR)
    main(ap.parse_args().out)
