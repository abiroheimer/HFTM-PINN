"""Phase 5 feature reconstruction: rebuild the 8 invariant model inputs from a
LIVE OpenFOAM solve, so the ML stress can be recomputed each outer iteration
(field-consistent coupling) instead of frozen once.

Reads the fields the features depend on from an OpenFOAM time directory:
    grad(U)  (volTensorField, 9 comps xx xy xz yx yy yz zx zy zz)
    k, omega, nut  (volScalarField)
and reuses the training dataset's komega_wallDistance for the case (the mesh is
identical cell-for-cell, verified by the export_tauml centre check, so the wall
distance is a fixed geometric field we can reuse rather than recompute).

It assembles a DataFrame with EXACTLY the column names src/hftm/features.py
expects (komega_S_*, komega_R_*, komega_k, komega_epsilon, komega_nut,
komega_wallDistance) so invariant_features() and pope_bases_and_invariants()
work unchanged. epsilon = Cmu*k*omega (Cmu=0.09).

Conventions (verified offline against the dataset's own komega_gradU columns,
relL2 ~1e-6):
    S_ij = 0.5*(gradU_ij + gradU_ji)          (symmetric; unambiguous)
    R_12 = 0.5*(gradU_12 - gradU_21)          (sign irrelevant: all 8 invariants
                                               use R only in EVEN powers)
    epsilon = 0.09 * k * omega

VERIFICATION GATE (--gate): rebuild features from the CONVERGED BASELINE fields
and compare the 8 invariants against invariant_features() on the dataset rows.
Requires per-feature R^2 > 0.95 to proceed (Phase-5 mandatory gate).

Usage (gate):
    python scripts/refeature.py --gate \
        --gradU <t>/grad(U) --k <t>/k --omega <t>/omega --nut <t>/nut \
        --case case_1p0

Usage (build + predict tau for a solver iteration):
    python scripts/refeature.py \
        --gradU <t>/grad(U) --k <t>/k --omega <t>/omega --nut <t>/nut \
        --case case_1p0 --tag pinn_ood --out tauML_new
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C          # noqa: E402
from src.hftm import data as D, features as F  # noqa: E402
import aposteriori_lib as A  # noqa: E402
import export_tauml as ET    # noqa: E402

CMU = 0.09


def _scalar(path, ncells):
    v = A.read_foam_scalar(path)
    if len(v) == 1:
        v = np.full(ncells, v[0])
    return v


def build_feature_df(gradU_path, k_path, omega_path, nut_path, walldist):
    """Assemble the komega_* feature DataFrame from live OpenFOAM fields."""
    G = A.read_foam_tensor9(gradU_path)          # (N,9)
    n = len(G)
    k = _scalar(k_path, n)
    omega = _scalar(omega_path, n)
    nut = _scalar(nut_path, n)
    if len(walldist) != n:
        raise SystemExit(f"wallDistance len {len(walldist)} != cells {n}")

    Gxx, Gxy, Gxz = G[:, 0], G[:, 1], G[:, 2]
    Gyx, Gyy, Gyz = G[:, 3], G[:, 4], G[:, 5]
    Gzx, Gzy, Gzz = G[:, 6], G[:, 7], G[:, 8]

    eps = CMU * k * omega
    df = pd.DataFrame({
        "komega_S_11": Gxx,
        "komega_S_12": 0.5 * (Gxy + Gyx),
        "komega_S_13": 0.5 * (Gxz + Gzx),
        "komega_S_22": Gyy,
        "komega_S_23": 0.5 * (Gyz + Gzy),
        "komega_S_33": Gzz,
        # R = skew(gradU) in the DATASET's convention. The dataset's komega_gradU
        # is the TRANSPOSE of OpenFOAM's grad(U) (verified: G_xy matches dataset
        # gradU_21), so the dataset's R = 0.5(gradU - gradU^T) equals 0.5(G^T - G)
        # in OpenFOAM components. Using 0.5(G - G^T) negates R, which is invisible
        # to the (R-even) invariants but flips the sign of the R-odd Pope basis
        # tensors (T2,T5,T7,T8,T10) -> wrong tau. So we take 0.5(G^T - G).
        "komega_R_12": 0.5 * (Gyx - Gxy),
        "komega_R_13": 0.5 * (Gzx - Gxz),
        "komega_R_23": 0.5 * (Gzy - Gyz),
        "komega_k": k,
        "komega_epsilon": eps,
        "komega_nut": nut,
        "komega_wallDistance": walldist,
    })
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise SystemExit(f"NaNs in reconstructed features: {bad}")
    return df


def r2(pred, ref):
    ss_res = np.sum((pred - ref) ** 2)
    ss_tot = np.sum((ref - ref.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gradU", required=True)
    ap.add_argument("--k", required=True)
    ap.add_argument("--omega", required=True)
    ap.add_argument("--nut", required=True)
    ap.add_argument("--case", default="case_1p0")
    ap.add_argument("--tag", default="pinn_ood")
    ap.add_argument("--ncells", type=int, default=14751)
    ap.add_argument("--gate", action="store_true",
                    help="run the Phase-5 feature-reconstruction gate and exit")
    ap.add_argument("--out", default=None, help="write tauML field here")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    df_all = D.load_merged(verbose=False)
    df_ds = df_all[df_all[C.CASE_COL] == args.case].reset_index(drop=True)
    if len(df_ds) != args.ncells:
        raise SystemExit(f"case rows {len(df_ds)} != ncells {args.ncells}")
    walldist = df_ds[C.WALLDIST_COL].to_numpy()

    df_live = build_feature_df(args.gradU, args.k, args.omega, args.nut, walldist)

    if args.gate:
        Xr = F.invariant_features(df_live).to_numpy()
        Xd = F.invariant_features(df_ds).to_numpy()
        print(f"Feature-reconstruction gate ({args.case}, {args.ncells} cells):")
        print(f"{'feature':14s}  {'R2':>8s}  {'relL2':>9s}  {'raw_RMS':>9s}  note")
        # A feature is 'degenerate' if its raw RMS is <1e-2 of the largest raw
        # RMS: in quasi-2D periodic-hill flow tr(S^3) and tr(R^2 S) are ~1000x
        # smaller than the dominant invariants and ->0 in the 2D limit, so their
        # R^2 is ill-conditioned. We report them but exempt them from the gate;
        # the decisive check is the tau-level validation below.
        raw_rms = np.array([np.sqrt((Xd[:, i] ** 2).mean())
                            for i in range(Xd.shape[1])])
        big = raw_rms.max()
        sig_ok = True
        for i, name in enumerate(C.INVARIANT_FEATURES):
            rr = r2(Xr[:, i], Xd[:, i])
            rl = np.linalg.norm(Xr[:, i] - Xd[:, i]) / max(
                np.linalg.norm(Xd[:, i]), 1e-30)
            degen = raw_rms[i] < 1e-2 * big
            note = "degenerate (~0 in 2D; exempt)" if degen else (
                "" if rr > 0.95 else "<-- FAIL")
            if not degen:
                sig_ok = sig_ok and rr > 0.95
            print(f"{name:14s}  {rr:8.4f}  {rl:9.2e}  {raw_rms[i]:9.2e}  {note}")

        # Decisive end-to-end gate: predicted tau from reconstructed features vs
        # from dataset features. This catches R-sign / basis errors the R-even
        # invariants cannot (learned the hard way in Phase 5 dev).
        sx, _ = ET.build_scaler_for_tag(df_all, args.tag)
        tau_r = ET.predict_tau(df_live, df_all, tag=args.tag, scaler=sx)
        tau_d = ET.predict_tau(df_ds, df_all, tag=args.tag, scaler=sx)
        comps = ["11", "12", "13", "22", "23", "33"]
        tau_rms = np.array([np.sqrt((tau_d[:, i] ** 2).mean()) for i in range(6)])
        tbig = tau_rms.max()
        print("\nTau-level validation (reconstructed vs dataset features):")
        tau_ok = True
        for i, c in enumerate(comps):
            rr = r2(tau_r[:, i], tau_d[:, i])
            degen = tau_rms[i] < 1e-2 * tbig
            note = "degenerate (~0 in 2D; exempt)" if degen else (
                "" if rr > 0.95 else "<-- FAIL")
            if not degen:
                tau_ok = tau_ok and rr > 0.95
            print(f"  tau_{c}: R2={rr:8.4f}  raw_RMS={tau_rms[i]:9.2e}  {note}")
        overall = np.linalg.norm(tau_r - tau_d) / np.linalg.norm(tau_d)
        print(f"  overall tau relL2 = {overall:.4e}")
        ok = sig_ok and tau_ok
        print(f"\nGATE (significant invariants R^2>0.95 AND significant tau "
              f"components R^2>0.95): {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    # otherwise: predict tau and (optionally) write the field
    tau = ET.predict_tau(df_live, df_all, tag=args.tag)
    if args.out:
        ET.write_tau_field(tau, args.out, boundary="phll", scale=args.scale)
        print(f"Wrote {args.out} (scale={args.scale})")
    np.save(Path(args.out or "tau_new").with_suffix(".npy"), tau)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
