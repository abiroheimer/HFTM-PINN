"""Phase 5 orchestrator: iterative field-consistent ML-stress coupling.

Outer loop (k=1..K) on the kOmega periodic-hills case at gamma:
  a) run frozenStressFoam for M inner iterations from the current state
  b) recompute grad(U) and read k/omega/nut from the latest time
  c) rebuild the 8 invariants + Pope basis (scripts/refeature) and predict tau
  d) damped update  tau <- (1-beta)*tau_prev + beta*tau_new
  e) write tau back, log ||dtau||_F/||tau_prev||, residuals, L2 vs DNS
Stops early if ||dtau|| < tol or L2 clearly diverges.

Runs from the Windows project root; drives WSL via `wsl -e bash -lc`. The case
lives on the Linux filesystem (never under /mnt/c per the known gotcha); only
field files are exchanged through /mnt/c.

Usage:
    python scripts/iterate_coupling.py --case case_1p0 --tag pinn_ood \
        --gamma 1.0 --beta 0.3 --K 10 --M 2000
"""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config as C  # noqa: E402
from src.hftm import data as D, features as F  # noqa: E402
import aposteriori_lib as A  # noqa: E402
import export_tauml as ET  # noqa: E402
import refeature as RF  # noqa: E402

FOAM = "source /usr/lib/openfoam/openfoam2312/etc/bashrc"
RUNROOT = "~/OpenFOAM/user1-v2312/run/phll_ml/work"
BRIDGE = Path("openfoam_out/p5/iter")  # windows-side field exchange dir


def wsl(cmd, check=True):
    full = ["wsl", "-e", "bash", "-lc", cmd]
    r = subprocess.run(full, capture_output=True, text=True)
    if check and r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        raise SystemExit(f"WSL command failed ({r.returncode}): {cmd[:120]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="case_1p0")
    ap.add_argument("--tag", default="pinn_ood")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--baseline", default="p1_komega",
                    help="converged kOmega baseline case (relative to work/)")
    ap.add_argument("--t0", type=int, default=10000, help="baseline start time")
    ap.add_argument("--ncells", type=int, default=14751)
    ap.add_argument("--ub", type=float, default=0.020188)
    ap.add_argument("--case_dir", default="p5_iter")
    ap.add_argument("--tol", type=float, default=0.01, help="||dtau|| stop tol")
    args = ap.parse_args()

    BRIDGE.mkdir(parents=True, exist_ok=True)
    cd = args.case_dir

    # dataset (for scaler, wallDistance) — load once
    df_all = D.load_merged(verbose=False)
    df_ds = df_all[df_all[C.CASE_COL] == args.case].reset_index(drop=True)
    walldist = df_ds[C.WALLDIST_COL].to_numpy()
    scaler, _ = ET.build_scaler_for_tag(df_all, args.tag)

    dns = "openfoam_out/dns_mean.dat"
    Ccen = "openfoam_out/C_centres"

    # RANS baseline L2 (gamma=0 reference)
    rans_L2 = A.evaluate_field(Ccen, "openfoam_out/p2/U_komega", dns,
                               args.ub)["overall"]
    print(f"RANS baseline L2 = {rans_L2:.5f}")

    # --- set up fresh iterative case from the converged baseline -------------
    print(f"Setting up {cd} from {args.baseline} at t={args.t0} ...")
    wsl(f"{FOAM} && cd {RUNROOT} && rm -rf {cd} && cp -r {args.baseline} {cd} && "
        f"cd {cd} && for d in [0-9]*; do [ \"$d\" != \"0\" ] && [ \"$d\" != "
        f"\"{args.t0}\" ] && rm -rf $d; done; "
        f"sed -i 's/application     simpleFoam;/application     "
        f"frozenStressFoam;/' system/controlDict; "
        f"sed -i 's/^purgeWrite.*/purgeWrite      3;/' system/controlDict; true")

    # seed tau_0 from the baseline features (== the one-shot tau)
    def fetch_fields(t):
        """postProcess grad(U) at time t and copy grad/k/omega/nut/U to BRIDGE."""
        wsl(f"{FOAM} && cd {RUNROOT}/{cd} && rm -f '{t}/grad(U)' && "
            f"postProcess -func 'grad(U)' -time {t} > /dev/null 2>&1; "
            f"cp '{t}/grad(U)' /mnt/c/Users/user1/Desktop/hftm-pinn/{BRIDGE.as_posix()}/gradU && "
            f"cp {t}/k /mnt/c/Users/user1/Desktop/hftm-pinn/{BRIDGE.as_posix()}/k && "
            f"cp {t}/omega /mnt/c/Users/user1/Desktop/hftm-pinn/{BRIDGE.as_posix()}/omega && "
            f"cp {t}/nut /mnt/c/Users/user1/Desktop/hftm-pinn/{BRIDGE.as_posix()}/nut && "
            f"cp {t}/U /mnt/c/Users/user1/Desktop/hftm-pinn/{BRIDGE.as_posix()}/U")

    def predict_from_time(t):
        fetch_fields(t)
        df_live = RF.build_feature_df(BRIDGE / "gradU", BRIDGE / "k",
                                      BRIDGE / "omega", BRIDGE / "nut", walldist)
        return ET.predict_tau(df_live, df_all, tag=args.tag, scaler=scaler)

    def write_tau_to_time(tau, t):
        p = BRIDGE / "tauML"
        ET.write_tau_field(tau, p, boundary="phll", scale=args.gamma)
        wsl(f"cp /mnt/c/Users/user1/Desktop/hftm-pinn/{p.as_posix()} "
            f"{RUNROOT}/{cd}/{t}/tauML")

    def run_inner(t_start):
        t_end = t_start + args.M
        wsl(f"{FOAM} && cd {RUNROOT}/{cd} && "
            f"sed -i 's/^startTime .*/startTime       {t_start};/' system/controlDict && "
            f"sed -i 's/^endTime .*/endTime         {t_end};/' system/controlDict && "
            f"sed -i 's/^writeInterval .*/writeInterval   {args.M};/' system/controlDict && "
            f"frozenStressFoam > log.iter_{t_end} 2>&1; echo done")
        # residuals
        out = wsl(f"cd {RUNROOT}/{cd} && grep -E 'Solving for Ux|Solving for p,' "
                  f"log.iter_{t_end} | tail -2 || true")
        return t_end, out.strip()

    # seed tau_prev from baseline
    print("Seeding tau_0 from baseline features (one-shot tau) ...")
    tau_prev = predict_from_time(args.t0)
    write_tau_to_time(tau_prev, args.t0)

    traj = []  # (k, time, dtau_rel, L2, res)
    t = args.t0
    for k in range(1, args.K + 1):
        t, res = run_inner(t)
        # copy U already fetched inside predict; but predict recomputes fields
        tau_new = predict_from_time(t)
        dtau = np.linalg.norm(tau_new - tau_prev) / max(
            np.linalg.norm(tau_prev), 1e-30)
        tau_upd = (1 - args.beta) * tau_prev + args.beta * tau_new
        write_tau_to_time(tau_upd, t)
        L2 = A.evaluate_field(Ccen, str(BRIDGE / "U"), dns, args.ub)["overall"]
        traj.append((k, t, dtau, L2))
        ux = [ln for ln in res.splitlines() if "Ux" in ln]
        print(f"[outer {k:2d}] t={t}  ||dtau||={dtau:.4f}  L2={L2:.5f}  "
              f"(RANS {rans_L2:.5f})  {ux[0].strip() if ux else ''}")
        tau_prev = tau_upd
        if dtau < args.tol:
            print(f"Converged: ||dtau|| {dtau:.4f} < tol {args.tol}. Stopping.")
            break
        if L2 > 1.5 * rans_L2:
            print(f"Diverging: L2 {L2:.4f} > 1.5*RANS. Stopping.")
            break

    # save trajectory + plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arr = np.array([(k, t, d, l) for (k, t, d, l) in traj])
    np.savetxt(BRIDGE / "trajectory.csv", arr,
               header="outer_k,time,dtau_rel,L2", delimiter=",", comments="")
    fig, ax1 = plt.subplots(figsize=(6.5, 4))
    ax1.plot(arr[:, 0], arr[:, 3], "o-", color="#2b6cb0", label="L2 (coupled)")
    ax1.axhline(rans_L2, color="gray", ls="--", label=f"RANS {rans_L2:.4f}")
    ax1.axhline(0.33619, color="crimson", ls=":",
                label="one-shot 0.33619")
    ax1.set_xlabel("outer iteration k")
    ax1.set_ylabel("overall L2(U/Ub)")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(arr[:, 0], arr[:, 2], "s--", color="green", alpha=0.6,
             label="||dtau||")
    ax2.set_ylabel("||tau_new - tau_prev|| / ||tau_prev||", color="green")
    ax1.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Iterative coupling ({args.case}, gamma={args.gamma}, "
                 f"beta={args.beta})")
    fig.tight_layout()
    fig.savefig(BRIDGE / "coupling_trajectory.png", dpi=160)
    print(f"\nWrote {BRIDGE/'trajectory.csv'} and coupling_trajectory.png")
    print(f"Final coupled L2 = {traj[-1][3]:.5f}  |  one-shot 0.33619  |  "
          f"RANS {rans_L2:.5f}")


if __name__ == "__main__":
    main()
