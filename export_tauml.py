"""Export trained-PINN Reynolds stresses for one flow case as an OpenFOAM
volSymmTensorField ("tauML"), for the a-posteriori frozen-stress test.

Run from the project root (same place you run scripts/03_train_pinn.py):

    python export_tauml.py --case case_1p0 --tag pinn_ood \
        --ncells 14751 --out tauML

It reproduces scripts/_common.prepare's scaling EXACTLY: it fits the feature
scaler on the SAME training split the chosen checkpoint used (so the model
sees inputs identical in distribution to training), then applies it to the
target case. For a genuine generalization test use --tag pinn_ood (periodic
hills were held out of that model's training).

Alignment: the McConkey dataset and the Xiao OpenFOAM case share the same
mesh, so dataset row order == OpenFOAM cell order for a given case. This
script verifies the row count matches --ncells and (optionally) checks the
cell-centre coordinates against a writeCellCentres dump before trusting it.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch

# --- project imports (same bootstrap the scripts use) ----------------------
import sys
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from src.hftm import data as D, features as F
from src.hftm.features import fit_scaler, transform_clip
from src.hftm.models import PhysicsTBNN
from src.hftm.pinn_tb import predict_ptb


VOIGT = ["11", "12", "13", "22", "23", "33"]  # predict_ptb output order


def build_scaler_for_tag(df, tag):
    """Refit the feature scaler on the training split matching the tag.
    pinn_ood -> ood split (periodic hills held out); anything else -> random.
    Mirrors _common.prepare so the model sees identically-scaled inputs.
    """
    if "ood" in tag:
        split, ood_prefix = "ood", None  # default OOD holds out periodic hills
    else:
        split, ood_prefix = "random", None
    splits = D.split_cases(df, mode=split, ood_prefix=ood_prefix)
    m_tr, _, _ = D.masks_from_splits(df, splits)
    X_all = F.invariant_features(df).to_numpy(dtype=np.float64)
    sx = fit_scaler(X_all[m_tr])
    return sx, split


def foam_header(obj, ncells):
    return (
        "/*--------------------------------*- C++ -*----------------------"
        "------------*\\\n"
        "| =========                 |                                    "
        "             |\n"
        "|  \\\\    /   F ield         | OpenFOAM: exported ML Reynolds "
        "stress          |\n"
        "\\*---------------------------------------------------------------"
        "------------*/\n"
        "FoamFile\n{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        "    class       volSymmTensorField;\n"
        "    location    \"0\";\n"
        f"    object      {obj};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * "
        "* * * * //\n\n"
        "dimensions      [0 2 -2 0 0 0 0];\n\n"
        "internalField   nonuniform List<symmTensor>\n"
        f"{ncells}\n(\n"
    )


def boundary_field(kind="phll"):
    """Per-patch boundaryField for the tauML volSymmTensorField.

    The generic '.*' calculated catch-all CRASHES on the cyclic inlet/outlet
    patches of the periodic-hills case, so the default writes each patch
    explicitly: walls calculated, cyclic patches cyclic, empty patch empty.
    """
    if kind == "generic":
        return ('boundaryField\n{\n    ".*"\n    {\n'
                "        type            calculated;\n"
                "        value           uniform (0 0 0 0 0 0);\n"
                "    }\n}\n\n"
                "// ************************************************************"
                "************* //\n")
    return (
        "boundaryField\n{\n"
        "    bottomWall\n    {\n"
        "        type            calculated;\n"
        "        value           uniform (0 0 0 0 0 0);\n"
        "    }\n"
        "    topWall\n    {\n"
        "        type            calculated;\n"
        "        value           uniform (0 0 0 0 0 0);\n"
        "    }\n"
        "    inlet\n    {\n        type            cyclic;\n    }\n"
        "    outlet\n    {\n        type            cyclic;\n    }\n"
        "    defaultFaces\n    {\n        type            empty;\n    }\n"
        "}\n\n"
        "// ************************************************************"
        "************* //\n")


def load_model(tag, n_features, ckpt=None):
    """Load the PhysicsTBNN checkpoint for a tag (or an explicit path)."""
    ckpt = Path(ckpt) if ckpt else (C.CKPT / f"{tag}_best.pt")
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    model = PhysicsTBNN(n_features=n_features)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model, ckpt


def predict_tau(df_case, df_all, tag="pinn_ood", ckpt=None, scaler=None):
    """Predict the ML Reynolds stress (N,6, Voigt [11,12,13,22,23,33]) for a
    case DataFrame, using the scaler fit on the tag's training split.

    df_case must contain the komega_S_*, komega_R_*, komega_k, komega_epsilon,
    komega_nut, komega_wallDistance columns (invariant_features + Pope basis).
    Pass a prebuilt `scaler` to avoid refitting across iterations. Importable by
    Phase-5 refeature.py so the scaler/model construction is never forked.
    """
    if scaler is None:
        scaler, _ = build_scaler_for_tag(df_all, tag)
    X = F.invariant_features(df_case).to_numpy(dtype=np.float64)
    Xs = transform_clip(scaler, X)
    _, basis = F.pope_bases_and_invariants(df_case)
    k_rans = np.maximum(df_case[C.K_COL].to_numpy(), 0.0)
    model, _ = load_model(tag, Xs.shape[1], ckpt)
    return predict_ptb(model, Xs.astype("float32"),
                       basis.astype("float32"), k_rans.astype("float32"))


def write_tau_field(tau, out_path, boundary="phll", scale=1.0):
    """Write a (N,6) tau array as an OpenFOAM volSymmTensorField."""
    tau = tau * scale
    out = Path(out_path)
    with out.open("w") as f:
        f.write(foam_header(out.name, len(tau)))
        for row in tau:
            f.write("({:.8e} {:.8e} {:.8e} {:.8e} {:.8e} {:.8e})\n".format(
                row[0], row[1], row[2], row[3], row[4], row[5]))
        f.write(")\n;\n\n")
        f.write(boundary_field(boundary))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case_1p0")
    ap.add_argument("--tag", default="pinn_ood",
                    help="checkpoint tag; 'pinn_ood' = periodic hills held out")
    ap.add_argument("--ncells", type=int, default=14751)
    ap.add_argument("--out", default="tauML")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="gamma: multiply tau by this before writing. dev() is "
                         "linear so scaling the file == scaling the injected "
                         "correction (Phase 3 blending sweep).")
    ap.add_argument("--boundary", choices=["phll", "generic"], default="phll",
                    help="'phll' writes the per-patch boundaryField the periodic-"
                         "hills case needs (cyclic patches would crash on the "
                         "generic '.*' catch-all). 'generic' keeps the old '.*'.")
    ap.add_argument("--ckpt", default=None,
                    help="explicit checkpoint path (default outputs/checkpoints/<tag>_best.pt)")
    ap.add_argument("--verify-centres", default=None,
                    help="path to OpenFOAM writeCellCentres 'C' file to cross-check ordering")
    args = ap.parse_args()

    df_all = D.load_merged(verbose=True)
    df = df_all[df_all[C.CASE_COL] == args.case].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"No rows for case '{args.case}'. Check --case.")
    print(f"{args.case}: {len(df)} rows")
    if len(df) != args.ncells:
        raise SystemExit(
            f"Row count {len(df)} != --ncells {args.ncells}. The dataset "
            f"case and the OpenFOAM mesh must match cell-for-cell. Aborting.")

    # Features + scaler (fit on the tag's training split, applied to this case)
    sx, split = build_scaler_for_tag(df_all, args.tag)
    print(f"Scaler fit on '{split}' training split (matches tag '{args.tag}').")

    tau = predict_tau(df, df_all, tag=args.tag, ckpt=args.ckpt, scaler=sx)
    print(f"Predicted tau shape {tau.shape} (order {VOIGT})")

    # Optional ordering sanity check against OpenFOAM cell centres
    if args.verify_centres:
        cc = _read_foam_vector(args.verify_centres)
        ds_xyz = df[[C.C1_COL, C.C2_COL, C.C3_COL]].to_numpy() \
            if hasattr(C, "C1_COL") else \
            df[["komega_C_1", "komega_C_2", "komega_C_3"]].to_numpy()
        if len(cc) == len(ds_xyz):
            d = np.linalg.norm(cc - ds_xyz, axis=1)
            print(f"Centre check: max|d|={d.max():.3e}, mean|d|={d.mean():.3e}")
            if d.max() > 1e-6:
                print("  WARNING: coordinates differ -> ordering may be off. "
                      "Consider nearest-neighbour remap before trusting output.")
        else:
            print(f"  Centre count {len(cc)} != rows {len(ds_xyz)}; skip check.")

    # Optional blending scale (Phase 3). dev() is linear, so scaling the file
    # is equivalent to scaling gamma*dev(tauML) in the momentum equation.
    if args.scale != 1.0:
        print(f"Scaled tau by gamma={args.scale}")
    out = write_tau_field(tau, args.out, boundary=args.boundary, scale=args.scale)
    print(f"Wrote {out.resolve()}  ({len(tau)} cells)")


def _read_foam_vector(path):
    """Minimal reader for an OpenFOAM nonuniform List<vector> field ('C')."""
    txt = Path(path).read_text()
    start = txt.index("(", txt.index("List<vector>"))
    body = txt[start + 1:txt.index("\n)", start)]
    vals = []
    for line in body.splitlines():
        line = line.strip().strip("()")
        if not line:
            continue
        parts = line.split()
        if len(parts) == 3:
            vals.append([float(p) for p in parts])
    return np.array(vals)


if __name__ == "__main__":
    main()